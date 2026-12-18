import { useEffect, useRef, useState } from 'react';

// sigue la respuesta que otro aparato le pidio a este chat y avisa cuando termina
export default function useLiveRun(apiUrl, chatId, busy, onDone){
  const [run, setRun] = useState(null);
  const done = useRef(onDone);
  done.current = onDone;

  useEffect(() => {
    if(!chatId || busy) return undefined;
    let alive = true;
    let watching = false;
    let timer = null;

    const read = async () => {
      const res = await fetch(`${apiUrl}/api/chat/live?chatId=${encodeURIComponent(chatId)}`).then(answer => answer.json()).catch(() => null);
      if(!alive) return;

      if(res?.active){
        watching = true;
        setRun(res);
      } else if(res && watching){
        watching = false;
        await done.current(chatId);
        if(alive) setRun(null);
      }

      if(alive) timer = setTimeout(read, watching ? 1000 : 3000);
    };

    read();
    return () => {
      alive = false;
      clearTimeout(timer);
      setRun(null);
    };
  }, [apiUrl, chatId, busy]);

  return run;
}
