import { useEffect, useRef, useState } from 'react';

const page = 30;

// dibuja solo lo ultimo, carga mas al subir y suelta lo viejo al volver abajo. si el usuario sube ya no se le baja solo
export default function useChatScroll(resetKey){
  const [count, setCount] = useState(page);
  const stuck = useRef(true);
  const last = useRef(0);

  useEffect(() => {
    stuck.current = true;
    setCount(page);
  }, [resetKey]);

  const onScroll = (e) => {
    const el = e.currentTarget;
    const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
    const up = el.scrollTop < last.current;
    last.current = el.scrollTop;

    if(gap < 8 || (!up && gap < 80)){
      stuck.current = true;
      setCount(page);
      return;
    }

    if(up){
      stuck.current = false;

      if(el.scrollTop < 300){
        const height = el.scrollHeight;
        setCount(now => el.dataset.grown === String(height) ? now : (el.dataset.grown = String(height), now + page));
      }
    }
  };

  return {count, stuck, onScroll, more: () => { stuck.current = false; setCount(now => now + page); }};
}
