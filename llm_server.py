"""Запуск llama-server (llama.cpp) как локального процесса, переключение между Qwen4 35B и Qwen VL (--mmproj)."""
import os, re, json, time, socket, threading, subprocess, urllib.request, urllib.error
import downloader, paths
import model_catalog, model_status
import llm_optimizer as opt


def parse_counters(text):
    names = {"prompt_tokens_total", "prompt_seconds_total", "tokens_predicted_total", "tokens_predicted_seconds_total"}
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r"llamacpp:([a-z_]+)\s+([0-9.eE+\-]+)(?:\s+\d+)?", line.strip())
        if m and m[1] in names:
            try: out[m[1]] = float(m[2])
            except ValueError: pass
    return out


class LLMError(Exception):
    pass


class ThinkFilter:
    """Вырезает блоки <think>...</think> из потока."""
    def __init__(self):
        self.buf = ""
        self.inside = False

    def feed(self, s):
        self.buf += s
        out = ""
        while True:
            if self.inside:
                i = self.buf.find("</think>")
                if i < 0:
                    self.buf = self.buf[-7:]
                    return out
                self.buf = self.buf[i + 8:]
                self.inside = False
            else:
                i = self.buf.find("<think>")
                if i >= 0:
                    out += self.buf[:i]
                    self.buf = self.buf[i + 7:]
                    self.inside = True
                    continue
                keep = 0
                for k in range(1, 7):
                    if self.buf.endswith("<think>"[:k]):
                        keep = k
                out += self.buf[:len(self.buf) - keep]
                self.buf = self.buf[len(self.buf) - keep:]
                return out

    def flush(self):
        out = "" if self.inside else self.buf
        self.buf = ""
        return out


def strip_think(s):
    return re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LLM:
    def __init__(self, S, log=print, base_url=None):
        self.S, self.log, self.base = S, log, base_url
        self.proc = None
        self.n_cpu_moe = None
        self.active_role = None   # "text" (Qwen4 35B) | "vision" (Qwen VL)
        self._lock = threading.Lock()
        self.last_speed = None
        self.metrics = {}
        self._good_profile = None
        self.optimization = {}

    def healthy(self):
        if not self.base:
            return False
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def ensure_role(self, role, status=lambda s: None):
        """Гарантирует, что запущена нужная модель ('text' или 'vision'). При смене роли перезапускает сервер."""
        with self._lock:
            if self.active_role == role and self.healthy():
                return
            self.start(role=role, status=status)

    def start(self, role="text", status=lambda s: None):
        if role in ("fast", "code"): role = "text"
        if self.base and self.healthy() and self.active_role == role:
            return
        self.stop()
        backend = downloader.resolve_backend(self.S["backend"])
        engine_root = os.path.join(paths.LLAMA_DIR, opt.ENGINE_SUBDIR)
        exe = downloader.find_llama_server(os.path.join(engine_root, backend))
        if not exe:
            raise LLMError("llama-server не установлен")

        if role == "vision":
            folder = paths.MODEL_VISION_DIR
            label = "Qwen VL (зрение)"
            mmproj = downloader.mmproj_path(folder)
        else:
            folder = paths.MODEL_TEXT_DIR
            label = "Qwen4 35B (текст)"
            mmproj = None

        if role in model_catalog.MODELS:
            label, repo, quant = model_catalog.MODELS[role]
            folder = model_status.resolve_role_folder(paths, role)
            mmproj = None
            if not downloader.model_matches(folder, repo, quant):
                if hasattr(self,"confirm_download") and not self.confirm_download(label): raise LLMError("Загрузка отменена")
                status("Загрузка: " + label)
                downloader.ensure_model(folder, repo, quant, progress=getattr(self, "download_progress", None), log=self.log)
        if role=='text' and self.S.get('model_repo') and not downloader.model_matches(folder,self.S['model_repo'],self.S['model_quant']):
            raise LLMError('Основная модель не соответствует выбранному репозиторию/квантованию; перезапустите программу для установки')
        if not downloader.model_ready(folder):
            raise LLMError(f"Модель {label} не найдена в {folder}")

        model = downloader.model_path(folder)
        helptext=opt.help_text(exe)
        profiles=opt.candidates(self.S,helptext,role)
        key=opt.identity(exe,model,self.S) if role=='text' else None
        profile_file=os.path.join(paths.DATA,'llama-optimized-profiles.json')
        cached=opt.load_profile(profile_file,key,profiles,int(self.S.get('ctx',8192)),helptext,self.S)
        if cached:profiles=[cached]+[p for p in profiles if p!=cached]
        if role=='text':
            self.log('MoE Expert Cache: '+('поддерживается установленным движком' if opt.cache_supported(helptext) else 'не поддерживается; обычный GPU-first'))
        last=''; active=None
        def launch(profile):
            nonlocal last,active
            self.stop();active=None
            status(f'Запуск {label}: {profile[0]}…')
            try:
                self._launch(exe,model,profile,mmproj=mmproj,role=role)
                err=self._wait(status,label)
                if err is None:
                    active=profile;return True
            except Exception as e:err=str(e)
            last=str(err);self.stop();self.log(f'профиль {profile} не запустился: {last[-600:]}')
            return False
        for profile in profiles:
            if launch(profile):break
        if active is None:raise LLMError(f'Не удалось запустить {label}.\n'+last[-800:])
        original=active
        measurements={}
        calibrate=(role=='text' and key and self.S.get('auto_tune',True) and not self.S.get('n_cpu_moe',0)
                   and cached!=active)
        if calibrate:
            trials=opt.calibration_trials(self.S,helptext,profiles,active)
            def measure(trial,i,total):
                nonlocal active
                if trial!=active and not launch(trial):return
                status(f'Автонастройка Radeon VII: тест {i}/{total} — {trial[0]}')
                try:
                    measurement=opt.benchmark(self.base)
                    if (trial[0]=='auto_mtp' or trial[0].endswith('_mtp')) and measurement.get('draft_n',0)<=0:
                        raise ValueError('MTP не создал черновые токены; не считаем ускорение подтверждённым')
                    measurements[trial]=measurement
                    self.log('Замер '+str(trial)+': '+str(measurement))
                except Exception as e:
                    self.log('Замер недоступен: '+str(e)[:200])
                    self.stop();active=None
            for i,trial in enumerate(trials,1):measure(trial,i,len(trials))
            # Refine the fastest measured cache profile, not the biggest allocation.
            caches=[p for p in measurements if opt.cache_variant(p[0])]
            if caches:
                best=min(caches,key=lambda p:measurements[p]['seconds'])
                mib,_,_=opt.cache_variant(best[0]);ctx=best[1]
                refine=[(f'cache{mib}_25',ctx)]
                if self.S.get('moe_mtp',True) and opt.mtp_supported(helptext):refine.append((f'cache{mib}_0_mtp',ctx))
                for i,trial in enumerate(refine,1):measure(trial,i,len(refine))
            ranked=sorted(measurements,key=lambda p:measurements[p]['seconds'])
            for winner in list(dict.fromkeys(ranked+[original]+profiles)):
                if active==winner or launch(winner):
                    if winner in measurements:
                        try:opt.save_profile(profile_file,key,winner,measurements)
                        except OSError as e:self.log('Сохранение профиля: '+str(e)[:160])
                    break
            if active is None:raise LLMError('После калибровки не удалось восстановить модель: '+last[-600:])
        self.n_cpu_moe=active[0];self.active_role=role;self.active_context=active[1]
        if role=='text':
            self._good_profile=active
            self.optimization={'profile':active[0],'context':active[1],'cache_supported':opt.cache_supported(helptext),
                               'measured':active in measurements,'reused':bool(cached==active),
                               'measurement':measurements.get(active,{})}
        self.log(f'llama-server готов [{role}]: {active}')
        status(f'Готово: {label}, профиль {active[0]}')

    def _launch(self, exe, model, profile, mmproj=None, role="text"):
        mode, ctx = profile
        variant = opt.cache_variant(mode)
        # Target hardware: Radeon VII 16 GiB. Cache alone cannot consume all VRAM.
        if variant and variant[0] >= 16384:
            raise LLMError("Expert Cache 16384 МиБ пропущен: на Radeon VII 16 ГиБ нужна память для остальных тензоров и вычислений")
        threads = int(self.S.get("threads", 12))
        self.active_context=ctx
        self.tokenizer_available=True
        port = _free_port()
        self.base = f"http://127.0.0.1:{port}"
        cmd = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port), "--jinja", "--metrics", "-c", str(ctx), "-np", "1"]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        cmd += opt.engine_args(self.S,opt.help_text(exe),mode,ctx,role)
        self.log("Запуск: " + subprocess.list2cmdline(cmd))
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with open(paths.SERVER_LOG, "wb") as out:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                         creationflags=flags, cwd=os.path.dirname(exe),
                                         env={k:v for k,v in os.environ.items() if k != "GGML_VK_FORCE_MAX_ALLOCATION_SIZE"})
        try:
            from winjob import contain
            contain(self.proc)
        except Exception as e:self.log("Windows Job Object: "+str(e)[:160])

    def _wait(self, status, label, timeout=900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return self._tail() or "llama-server завершился без сообщения"
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=3) as r:
                    if r.status == 200:
                        return None
            except urllib.error.HTTPError:
                pass
            except Exception:
                pass
            status(f"Загрузка {label} в видеопамять (16 ГБ)… {int(time.time() - t0)} с")
            time.sleep(1.0)
        return "таймаут загрузки модели"

    def _tail(self):
        try:
            with open(paths.SERVER_LOG, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 3000))
                return f.read().decode("utf8", "replace")
        except Exception:
            return "llama-server завершился"

    def stop(self):
        p = self.proc
        self.active_role = None
        self.base = None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(8)
            except Exception:
                p.kill()
                try:p.wait(8)
                except Exception as e:
                    raise LLMError("Предыдущий llama-server не остановился; новый процесс не запускается. Перезапустите Windows.") from e
        self.proc = None

    def _body(self, messages, max_tokens, temperature, stream, thinking):
        S = self.S
        body = {"messages": messages, "stream": stream, "timings_per_token": stream,
                "max_tokens": int(max_tokens or S["max_new"]), "cache_prompt": True,
                "temperature": S["temperature"] if temperature is None else temperature,
                "chat_template_kwargs": {"enable_thinking": bool(S["thinking"] if thinking is None else thinking)}}
        if not body["chat_template_kwargs"]["enable_thinking"]:
            body["thinking_budget_tokens"]=0
        if stream:
            body["stream_options"] = {"include_usage": True}
            body["return_progress"] = True
        return body

    def _request_body(self, body):
        """Use advertised capabilities, not HTTP success as proof of thinking support."""
        if body['chat_template_kwargs']['enable_thinking']:
            return body
        try:
            with urllib.request.urlopen(self.base + '/props', timeout=3) as r:
                props = json.loads(r.read())
            caps = props.get('chat_template_caps') or {}
            if 'none' in (caps.get('reasoning_effort_levels') or []) and 'none' not in (caps.get('reasoning_effort_rejected') or []):
                body['reasoning_effort'] = 'none'
        except Exception:
            pass
        return body

    def _open_chat(self, body):
        """Retry only explicit parameter rejection before a successful HTTP response."""
        optional = ('return_progress', 'stream_options', 'timings_per_token',
                    'thinking_budget_tokens', 'reasoning_effort', 'chat_template_kwargs', 'cache_prompt')
        while True:
            req = urllib.request.Request(self.base + '/v1/chat/completions',
                data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
            try:
                return urllib.request.urlopen(req, timeout=900)
            except urllib.error.HTTPError as e:
                if e.code not in (400, 422):
                    raise
                with e:
                    detail = e.read(8192).decode('utf8', 'replace')
                # Never remove random parameters for context overflow or unrelated errors.
                key = next((k for k in optional if k in body and k.lower() in detail.lower()), None)
                if key is None or not re.search(r'unsupported|unknown|unrecognized|unexpected|invalid|not allowed|not supported|extra.forbidden', detail, re.I):
                    raise LLMError(f'HTTP {e.code}: {detail[:500]}') from e
                body.pop(key)
                self.metrics.setdefault('dropped_parameters', []).append(key)
                self.log(f'llama-server HTTP {e.code}: удалён несовместимый параметр {key}')

    def _thinking_report(self, enabled, reasoning, visible):
        self.metrics['reasoning_chars'] = len(reasoning)
        self.metrics['visible_chars'] = len(visible)
        self.metrics['thinking_requested'] = enabled
        self.metrics['thinking_observation'] = ('observed' if reasoning else 'not_observed')
        if not enabled and reasoning:
            self.log(f'Обычный режим: обнаружены рассуждения ({len(reasoning)} символов)')
        elif not enabled:
            self.log('Обычный режим: рассуждения в полученном тексте не обнаружены; скрытые токены не исключены')

    def estimate_prompt_tokens(self,messages):
        """Local tokenizer, not another model generation. Leave a template overhead margin."""
        text='\n'.join(str(m.get('content','')) for m in messages)
        if getattr(self,'tokenizer_available',True) is False:return len(text)//2+100
        try:
            req=urllib.request.Request(self.base+'/tokenize',data=json.dumps({'content':text,'add_special':True}).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=2) as r:obj=json.load(r)
            tokens=obj.get('tokens')
            if isinstance(tokens,list):return len(tokens)+48+len(messages)*12
        except Exception:self.tokenizer_available=False
        return len(text)//2+100

    def _record_metrics(self, obj):
        progress = obj.get("prompt_progress") or {}
        if isinstance(progress, dict):
            total, processed, ms = (progress.get(k) for k in ("total", "processed", "time_ms"))
            if isinstance(total, int) and total >= 0: self.metrics["prompt_tokens"] = total
            if isinstance(processed, int) and processed >= 0:
                self.metrics["processed_prompt_tokens"] = processed
                if isinstance(ms, (int,float)) and ms > 0:
                    cache = progress.get("cache", 0)
                    if not isinstance(cache, int): cache = 0
                    self.metrics["prompt_speed"] = max(0, processed-cache)*1000/ms
        timings = obj.get("timings") or {}
        usage = obj.get("usage") or {}
        for src, dst in (("predicted_per_second", "speed"), ("prompt_per_second", "prompt_speed"),
                         ("predicted_n", "tokens"), ("prompt_n", "processed_prompt_tokens")):
            v = timings.get(src)
            if isinstance(v, (int, float)) and v >= 0:
                self.metrics[dst] = v
                self.metrics["_exact_"+dst] = True
        for src, dst in (("completion_tokens", "tokens"), ("prompt_tokens", "prompt_tokens")):
            v = usage.get(src)
            if isinstance(v, int) and v >= 0:
                self.metrics[dst] = v
                self.metrics["_exact_"+dst] = True
        for count, ms, dest in (("predicted_n", "predicted_ms", "speed"), ("prompt_n", "prompt_ms", "prompt_speed")):
            n, t = timings.get(count), timings.get(ms)
            if dest not in self.metrics and isinstance(n, (int, float)) and isinstance(t, (int, float)) and t > 0:
                self.metrics[dest] = n * 1000 / t
        if "speed" in self.metrics:
            self.last_speed = self.metrics["speed"]

    def _read_counters(self):
        if not self.proc or not self.base: return {}
        try:
            with urllib.request.urlopen(self.base + "/metrics", timeout=1.5) as r:
                return parse_counters(r.read().decode("utf8", "replace"))
        except Exception: return {}

    def _poll_counters(self, baseline, target, stop):
        while not stop.wait(0.7):
            self._apply_counters(baseline, self._read_counters(), target)

    @staticmethod
    def _apply_counters(baseline, now, target):
        for count, seconds, dest, speed in (("prompt_tokens_total", "prompt_seconds_total", "processed_prompt_tokens", "prompt_speed"), ("tokens_predicted_total", "tokens_predicted_seconds_total", "tokens", "speed")):
            if count not in baseline or count not in now: continue
            n = now[count] - baseline[count]
            if n <= 0: continue
            target.setdefault(dest, int(n))
            # Update live counter until exact SSE usage/timings supersede it.
            if not target.get("_exact_"+dest): target[dest] = int(n)
            dt = now.get(seconds,0)-baseline.get(seconds,0)
            if dt > 0 and not target.get("_exact_"+speed): target[speed] = n/dt

    def _log_offset(self):
        try: return os.path.getsize(paths.SERVER_LOG) if self.proc else None
        except OSError: return None

    def _log_metrics(self, offset):
        if offset is None: return
        try:
            with open(paths.SERVER_LOG, "rb") as f:
                f.seek(offset)
                text = f.read().decode("utf8", "replace")
            for kind, count, speed in re.findall(r"(prompt eval time|eval time)\s*=.*?/\s*(\d+)\s+(?:tokens|runs).*?,\s*([\d.]+)\s+tokens per second", text):
                if kind == "prompt eval time":
                    self.metrics.setdefault("prompt_speed", float(speed))
                    self.metrics.setdefault("processed_prompt_tokens", int(count))
                else:
                    self.metrics.setdefault("speed", float(speed))
                    self.metrics.setdefault("tokens", int(count))
            if "speed" in self.metrics: self.last_speed = self.metrics["speed"]
        except OSError: pass

    def chat_stream(self, messages, max_tokens=None, temperature=None, stop=None, thinking=None):
        self.metrics = {}
        self.last_finish_reason=None
        baseline = self._read_counters()
        done = threading.Event()
        worker = None
        if baseline:
            worker = threading.Thread(target=self._poll_counters, args=(baseline,self.metrics,done),daemon=True)
            worker.start()
        try:
            yield from self._chat_stream(messages,max_tokens,temperature,stop,thinking)
        finally:
            done.set()
            if worker: worker.join(2)
            self._apply_counters(baseline,self._read_counters(),self.metrics)
            self.last_speed = self.metrics.get("speed")
            self.metrics["finished"] = True

    def _chat_stream(self, messages, max_tokens=None, temperature=None, stop=None, thinking=None):
        body = self._body(messages, max_tokens, temperature, True, thinking)
        enabled = body['chat_template_kwargs']['enable_thinking']
        flt = ThinkFilter()
        started = time.monotonic()
        offset = self._log_offset()
        self.last_speed = None
        raw_content, reasoning, visible = [], [], []
        done = cancelled = False
        with self._open_chat(self._request_body(body)) as r:
            for raw in r:
                if stop and stop():
                    cancelled = True
                    break
                line = raw.decode('utf8', 'replace').strip()
                if not line.startswith('data:'): continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError as e:
                    raise LLMError('Некорректный SSE-пакет') from e
                if obj.get('error'):
                    raise LLMError(str(obj['error']))
                self._record_metrics(obj)
                choices = obj.get('choices') or []
                if not choices: continue
                choice = choices[0]
                delta = choice.get('delta') or {}
                if choice.get('finish_reason'): self.last_finish_reason = choice['finish_reason']
                piece = delta.get('content') or ''
                thought = delta.get('reasoning_content') or ''
                if piece or thought: self.metrics.setdefault('first', time.monotonic()-started)
                if thought:
                    reasoning.append(thought)
                    self.metrics['reasoning_chars'] = self.metrics.get('reasoning_chars', 0) + len(thought)
                if piece:
                    raw_content.append(piece)
                    out = flt.feed(piece)
                    if out:
                        visible.append(out)
                        self.metrics.setdefault('first_visible', time.monotonic()-started)
                        self.metrics['visible_chars'] = self.metrics.get('visible_chars', 0) + len(out)
                        yield out
        self._log_metrics(offset)
        if not done and not cancelled and not self.last_finish_reason:
            self.last_finish_reason = 'interrupted'
            raise LLMError('Поток оборвался без подтверждения завершения; повтор не выполнялся')
        tail = flt.flush()
        if tail and not cancelled:
            visible.append(tail)
            yield tail
        raw_text = ''.join(raw_content)
        inline = re.findall(r'<think>(.*?)(?:</think>|$)', raw_text, re.S)
        self._thinking_report(enabled, ''.join(reasoning)+''.join(inline), ''.join(visible))

    def complete(self, messages, max_tokens=800, temperature=0.1, thinking=False):
        body = self._body(messages, max_tokens, temperature, False, thinking)
        enabled = body['chat_template_kwargs']['enable_thinking']
        self.metrics = {}
        self.last_speed = None
        offset = self._log_offset()
        with self._open_chat(self._request_body(body)) as r:
            obj = json.loads(r.read().decode('utf8'))
        if obj.get('error'): raise LLMError(str(obj['error']))
        self._record_metrics(obj)
        self._log_metrics(offset)
        msg = obj['choices'][0]['message']
        raw = msg.get('content') or ''
        inline = re.findall(r'<think>(.*?)(?:</think>|$)', raw, re.S)
        visible = re.sub(r'<think>.*?(?:</think>|$)', '', raw, flags=re.S).strip()
        self._thinking_report(enabled, (msg.get('reasoning_content') or '')+''.join(inline), visible)
        return visible
