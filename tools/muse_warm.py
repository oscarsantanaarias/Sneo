import subprocess,sys,time,json,socket,tempfile,urllib.request,re
from pathlib import Path
if len(sys.argv)!=2:
    sys.exit("Usage: py -3 tools/muse_warm.py MODEL.gguf")
with tempfile.TemporaryDirectory(dir="build") as tmp:
    m=Path(sys.argv[1]).resolve(strict=True)
    (Path(tmp)/"trial.json").write_text(json.dumps(dict(acceptRequests=False,vision=False,secondGpu=False,context=4096,backend="gpu",mainGpu=0,apiListen="local",speculate=True)))
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    def request(path,data=None):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}"+path,data=None if data is None else json.dumps(data).encode(),timeout=240) as f:
            return json.load(f)
    with open("build/cuda-api.log","w") as log:
        p=subprocess.Popen([str(Path("build/cuda_master.exe").resolve()),str(port),"0","0",str(m.parent),str(m),"--pool","trial.json"],cwd=tmp,stdout=log,stderr=log)
        try:
            for i in range(300):
                time.sleep(1)
                if p.poll()!=None: raise RuntimeError(p.returncode)
                try: status=request("/api/models")
                except OSError: continue
                if status.get("problem"): raise RuntimeError(status["problem"])
                if status.get("ready"):break
            else: raise RuntimeError("Load timeout")
            prompt="Crea un HTML completo en espanol para una cafeteria llamada Luna. Fondo oscuro, titulo, dos cafes con precios y un boton para reservar por correo. CSS integrado. Menos de 100 palabras. Devuelve solo HTML sin Markdown."
            def ask(label,msg,limit):
                start=time.monotonic()
                result=request("/v1/chat/completions",dict(model=m.stem,temperature=0,messages=[dict(role="user",content=msg)],max_tokens=limit,stream=False))
                text=result["choices"][0]["message"]["content"]
                lines=Path(log.name).read_text(errors="replace").splitlines()
                rate=next(line for line in reversed(lines) if line.startswith("generated "))
                values=re.findall(r"\(([\d.]+) tok/s\)",rate)
                print(label,"decode / prefill",*values,"tok/s",result.get("usage"),flush=True)
                if msg==prompt:
                    assert text.strip().endswith("</html>")
                    assert not result["usage"]["prompt_tokens_details"]["cached_tokens"]
                return text
            cold=ask("cold",prompt,320)
            start=time.monotonic()
            i=0
            while time.monotonic()-start<35:
                i+=1
                ask("warmup",f"Build a complete HTML site for a bookstore with 60 books and CSS. Include the detailed description of each book, with a unique title and price. Version {i}. Only HTML.",1800)
            print("warm seconds",time.monotonic()-start,flush=True)
            for i in range(3):
                text=ask("warm"+str(i+1),prompt,320)
                print("same output",text==cold,flush=True)
        finally:
            if p.poll()==None:
                try: request("/api/shutdown",{});p.wait(timeout=10)
                except Exception: p.terminate();p.wait()
