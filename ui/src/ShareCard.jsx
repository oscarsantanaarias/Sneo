import React from 'react';
import { useEffect, useState } from 'react';
import { tr } from './i18n.js';

export default function ShareCard({apiUrl}){
  const [state, setState] = useState(null);
  const [notice, setNotice] = useState('');
  const [copied, setCopied] = useState('');
  const [log, setLog] = useState(null);

  const readLog = async () => {
    const res = await fetch(`${apiUrl}/api/share/log`).then(answer => answer.json()).catch(() => null);
    setLog(res?.entries || []);
  };

  const call = async (method = 'GET', route = '', body = null) => {
    try {
      const answer = await fetch(`${apiUrl}/api/share${route}`, {method, headers: {'Content-Type': 'application/json'}, body: body ? JSON.stringify(body) : undefined});
      setState(await answer.json());
      setNotice('');
    } catch(e) {
      setNotice(e.message);
    }
  };

  useEffect(() => {
    call();
  }, []);

  useEffect(() => {
    if(!state?.starting) return undefined;
    const timer = setInterval(() => call(), 1000);
    return () => clearInterval(timer);
  }, [state?.starting]);

  const copy = async (name, text) => {
    await navigator.clipboard.writeText(text);
    setCopied(name);
  };

  const row = (name, label, value) => (
    <div className="phone-device">
      <div>
        <strong>{label}</strong>
        <code className="phone-link">{value}</code>
      </div>
      <button type="button" className="agents-small" onClick={() => copy(name, value)}>
        {copied === name ? tr('Copied') : tr('Copy')}
      </button>
    </div>
  );

  return (
    <section className="card">
      <div className="card-head">
        <h3>{tr('Share with a friend')}</h3>
        <label className="phone-switch">
          <input type="checkbox" checked={Boolean(state?.enabled)} disabled={!state} onChange={(e) => call('POST', '', {enabled: e.target.checked})} />
          <span>{state?.enabled ? tr('On') : tr('Off')}</span>
        </label>
      </div>
      <span className="agents-hint">{tr('Your friend uses the model loaded here from their own agent. They can only talk to the model: whatever their agent runs, runs on their PC.')}</span>
      <label className="agents-field">
        <span>{tr('Model to share')}</span>
        <select value={state?.shared || 'first'} disabled={!state} onFocus={() => call()} onChange={(e) => call('POST', '/model', {shared: e.target.value})}>
          <option value="first">{`${tr('First model')} · ${state?.models?.first || tr('not loaded')}`}</option>
          <option value="second">{`${tr('Second model')} · ${state?.models?.second || tr('not loaded')}`}</option>
        </select>
      </label>
      {(notice || state?.problem) && <span className="agents-notice">{notice || state.problem}</span>}
      {state?.starting && <span className="agents-hint">{tr('Opening the connection, the first time it downloads the tunnel program...')}</span>}
      {state?.url && row('url', tr('API address'), state.url)}
      {state?.url && row('key', tr('API key'), state.key)}
      {state?.url && (
        <button type="button" className="agents-small" onClick={() => call('POST', '/key')}>
          <i className="fa-solid fa-rotate"></i> {tr('New key')}
        </button>
      )}
      <button type="button" className="agents-small" onClick={() => log ? setLog(null) : readLog()}>
        <i className="fa-solid fa-clock-rotate-left"></i> {log ? tr('Hide activity') : tr('See what they asked')}
      </button>
      {log && <button type="button" className="agents-small" onClick={readLog}><i className="fa-solid fa-rotate"></i> {tr('Refresh')}</button>}
      {log && !log.length && <span className="agents-hint">{tr('Nothing yet.')}</span>}
      {log && (
        <div className="share-log">
          {[...log].reverse().map((item, index) => (
            <details key={`${item.at}-${index}`}>
              <summary>{new Date(item.at).toLocaleString()} · {item.ip} {item.country} · {item.status} · {item.asked.slice(0, 80) || item.answer.slice(0, 80)}</summary>
              <span className="agents-hint">{item.route} · {item.agent}</span>
              <pre>{item.asked}</pre>
              <pre>{item.answer}</pre>
            </details>
          ))}
        </div>
      )}
    </section>
  );
}
