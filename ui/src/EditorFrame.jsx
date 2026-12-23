import { useEffect, useRef } from 'react';
import { tr } from './i18n.js';

// el editor pesa mucho y no suelta lo suyo: vive en su propio marco, que se crea al abrir un archivo y se quita al cerrar el ultimo
export default function EditorFrame(props){
  const frame = useRef(null);
  const show = () => frame.current?.contentWindow?.showEditor?.(props);

  useEffect(show);

  return <iframe ref={frame} className="editor-frame" title={tr('Editor')} src="/editor.html" onLoad={show}></iframe>;
}
