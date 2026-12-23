import { createRoot } from 'react-dom/client';
import CodeEditor from './CodeEditor.jsx';
import { setLanguage } from './i18n.js';
import './style.css';

const root = createRoot(document.getElementById('root'));

window.showEditor = ({language, ...props}) => {
  setLanguage(language);
  root.render(<CodeEditor {...props} />);
};

// un clic aqui tambien cierra los menus de la app
window.addEventListener('mousedown', () => window.parent.document.body.dispatchEvent(new MouseEvent('mousedown', {bubbles: true})));
