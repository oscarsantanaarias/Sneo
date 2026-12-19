import React from 'react';
import { useEffect, useRef, useState } from 'react';
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { tr } from '../i18n.js';
import { readEvents } from '../agentsShared.js';
import useLiveRun from '../useLiveRun.js';
import useChatScroll from '../useChatScroll.js';

const modes = [
  {value: 'manual', label: 'Ask first'},
  {value: 'plan', label: 'Plan'},
  {value: 'auto', label: 'Auto'}
];

const html = (text) => ({__html: DOMPurify.sanitize(marked.parse(String(text || '')))});
const emptyLive = {status: '', thoughts: '', steps: [], speed: 0, queue: 0};

// el texto de un mensaje viejo no se vuelve a procesar con cada trozo que llega
const Reply = React.memo(({text}) => <div className="markdown-body" dangerouslySetInnerHTML={html(text)} />);

export default function MobileChat({projects = [], nav = null, footer = null}){
  const [chats, setChats] = useState([]);
  const [chatId, setChatId] = useState('');
  const [messages, setMessages] = useState([]);
  const [project, setProject] = useState('');
  const [mode, setMode] = useState('manual');
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [live, setLive] = useState(emptyLive);
  const [pending, setPending] = useState([]);
  const [drawer, setDrawer] = useState(false);
  const [notice, setNotice] = useState('');
  const [reading, setReading] = useState(false);
  const listRef = useRef(null);
  const steers = useRef([]);
  const {count: shownCount, stuck, onScroll, more} = useChatScroll(chatId);
  const visible = messages.filter(item => item.role === 'user' || item.role === 'assistant');

  const loadChats = async () => {
    const res = await fetch('/api/chats').then(answer => answer.json()).catch(() => ({}));
    const list = Array.isArray(res.chats) ? res.chats : [];
    setChats(list);
    return list;
  };

  const loadPending = async () => {
    const res = await fetch('/api/pending').then(answer => answer.json()).catch(() => ({}));
    setPending(Array.isArray(res.items) ? res.items : []);
  };

  const openChat = (chat) => {
    setChatId(chat.id);
    setMessages(Array.isArray(chat.messages) ? chat.messages : []);
    setProject(chat.project || '');

    if(chat.accessMode){
      setMode(chat.accessMode);
    }

    setDrawer(false);
  };

  const newChat = async () => {
    const res = await fetch('/api/chats', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({title: tr('Chat from the phone')})}).then(answer => answer.json()).catch(() => ({}));

    if(res.chat){
      setChats(prev => [res.chat, ...prev]);
      openChat({...res.chat, messages: []});
    }
  };

  useEffect(() => {
    (async () => {
      const settings = await fetch('/api/settings').then(answer => answer.json()).catch(() => ({}));

      if(settings.settings?.accessMode){
        setMode(settings.settings.accessMode);
      }

      const list = await loadChats();

      if(list[0]){
        openChat(list[0]);
      } else {
        await newChat();
      }

      loadPending();
    })();

    const timer = setInterval(loadPending, 8000);
    return () => clearInterval(timer);
  }, []);

  const remote = useLiveRun('', chatId, loading, async id => {
    const found = (await loadChats()).find(item => item.id === id);

    if(found){
      setMessages(Array.isArray(found.messages) ? found.messages : []);
    }
  });
  const busy = loading || Boolean(remote);
  const shown = loading ? live : remote;

  useEffect(() => {
    if(stuck.current) listRef.current?.scrollTo({top: listRef.current.scrollHeight});
  }, [messages.length, live.status, live.steps.length, live.thoughts, pending.length, remote?.steps.length, remote?.steers.length]);

  const save = async (id, list, where) => {
    await fetch(`/api/chats/${encodeURIComponent(id)}`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({messages: list, project: where, accessMode: mode})}).catch(() => {});
  };

  const answer = async (id, verdict) => {
    const req = await fetch(`/api/pending/${encodeURIComponent(id)}/${verdict}`, {method: 'POST'}).catch(() => null);
    const res = req ? await req.json().catch(() => ({})) : {};

    if(req && !req.ok){
      setNotice(res.message || tr('That request could not be answered'));
    }

    loadPending();
  };

  const stop = async () => {
    await fetch('/api/chat/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chatId})}).catch(() => {});
  };

  const send = async () => {
    const clean = text.trim();

    if(!clean || !chatId){
      return;
    }

    if(busy){
      setText('');

      if(loading){
        steers.current.push(clean);
        setMessages(prev => [...prev, {role: 'user', content: clean, steer: true}]);
      }

      await fetch('/api/chat/steer', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chatId, message: clean})}).catch(() => {});
      setLive(prev => ({...prev, status: tr('Sent, the agent reads it at its next step')}));
      return;
    }

    const before = messages.filter(item => !item.partial);
    const next = [...before, {role: 'user', content: clean}];
    const startedAt = Date.now();
    let final = null;
    let thoughts = '';
    let fresh = false;
    steers.current = [];
    stuck.current = true;

    setMessages(next);
    setText('');
    setLoading(true);
    setNotice('');
    setLive({...emptyLive, status: tr('Sending...')});

    try {
      const req = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({chatId, message: clean, history: before, project, accessMode: mode})
      });

      await readEvents(req, event => {
        if(event.type === 'queued'){
          setLive(prev => ({...prev, queue: Number(event.position) || 0, status: tr('Waiting for the model, {0} ahead', event.position)}));
        }

        if(event.type === 'started'){
          setLive(prev => ({...prev, queue: 0, status: tr('Thinking')}));
        }

        if(event.type === 'thought' && event.thought){
          thoughts = event.delta && fresh ? `${thoughts}${event.thought}` : thoughts ? `${thoughts}\n\n${event.thought}` : event.thought;
          fresh = Boolean(event.delta);
          setLive(prev => ({...prev, thoughts, status: tr('Thinking')}));
        }

        if(event.type === 'step' && event.step){
          setLive(prev => {
            const steps = [...prev.steps];
            const at = steps.findIndex(item => item.tool === event.step.tool && item.file === event.step.file && item.status === 'running');

            if(at >= 0 && event.step.status !== 'running'){
              steps[at] = event.step;
            } else {
              steps.push(event.step);
            }

            return {...prev, steps: steps.slice(-30), status: ''};
          });
        }

        if(event.type === 'tool' && !event.step && event.tool && !/^[a-z0-9_]+$/.test(String(event.tool))){
          setLive(prev => ({...prev, status: String(event.tool).replace(/\.+$/, '').replace(/^./, first => first.toUpperCase())}));
        }

        if(event.type === 'speed'){
          setLive(prev => ({...prev, speed: Number(event.speed) || 0, status: tr('Writing the reply')}));
        }

        if(event.type === 'writing'){
          setLive(prev => ({...prev, status: tr('Writing {0}', String(event.tool || tr('a tool call')).replace(/_/g, ' '))}));
        }

        if(event.type === 'approval' || event.type === 'approval-done'){
          loadPending();
        }

        if(event.type === 'done'){
          final = event;
        }

        if(event.type === 'error'){
          throw new Error(event.message);
        }
      });

      if(!final){
        throw new Error(tr('The server cut the answer. Try again.'));
      }

      const done = [...next, ...steers.current.map(content => ({role: 'user', content, steer: true})), {role: 'assistant', content: final.message, steps: final.steps || [], thoughts, duration: Math.round((Date.now() - startedAt) / 1000), mode}];
      setMessages(done);
      await save(chatId, done, project);
      loadChats();
    } catch(e) {
      setNotice(e.message);
      await save(chatId, [...next, ...steers.current.map(content => ({role: 'user', content, steer: true}))], project);
    } finally {
      setLoading(false);
      setLive(emptyLive);
      loadPending();
    }
  };

  const changeProject = (value) => {
    setProject(value);

    if(chatId){
      save(chatId, messages.filter(item => !item.partial), value);
    }
  };

  const title = chats.find(item => item.id === chatId)?.title || tr('Chat');

  return (
    <div className="m-chat">
      <div className="m-bar">
        <button type="button" className="icon-btn" title={tr('Chats')} onClick={() => setDrawer(prev => !prev)}><i className="fa-solid fa-bars"></i></button>
        <strong className="m-title">{title}</strong>
        <button type="button" className="icon-btn" title={tr('New chat')} onClick={newChat}><i className="fa-solid fa-pen-to-square"></i></button>
      </div>

      {drawer && (
        <div className="m-drawer">
          {nav}
          <div className="m-bar m-options">
            <select value={project} onChange={(e) => changeProject(e.target.value)} aria-label={tr('Project')}>
              <option value="">{tr('No project')}</option>
              {projects.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
            <select value={mode} onChange={(e) => setMode(e.target.value)} aria-label={tr('What the agent may do')}>
              {modes.map(item => <option key={item.value} value={item.value}>{tr(item.label)}</option>)}
            </select>
          </div>
          {chats.map(item => (
            <button key={item.id} type="button" className={item.id === chatId ? 'm-chat-item active' : 'm-chat-item'} onClick={() => openChat(item)}>
              <strong>{item.title}</strong>
              <span>{item.project || tr('No project')}</span>
            </button>
          ))}
          {footer}
        </div>
      )}

      {reading && shown && (
        <div className="m-reader">
          <div className="m-bar">
            <strong className="m-title">{tr('Thoughts')}</strong>
            <button type="button" className="icon-btn" title={tr('Close')} onClick={() => setReading(false)}><i className="fa-solid fa-xmark"></i></button>
          </div>
          <div className="m-reader-text">{shown.thoughts}</div>
        </div>
      )}

      <div className="m-list" ref={listRef} onScroll={onScroll}>
        {visible.length > shownCount && (
          <button type="button" className="show-earlier" onClick={more}>
            {tr('Show earlier messages ({0})', visible.length - shownCount)}
          </button>
        )}

        {visible.slice(-shownCount).map((item, i) => (
          item.role === 'user'
            ? <div key={i} className="m-bubble m-user">{item.content}</div>
            : (
              <div key={i} className="m-bubble m-agent">
                {item.thoughts && (
                  <details className="m-thoughts">
                    <summary>{tr('Thoughts')}</summary>
                    <div>{item.thoughts}</div>
                  </details>
                )}
                {item.steps?.length > 0 && (
                  <details className="m-steps">
                    <summary><i className="fa-solid fa-wrench"></i> {tr('{0} steps', item.steps.length)}</summary>
                    {item.steps.map((step, s) => <div key={s} className="m-step">{step.tool}{step.file ? ` · ${step.file}` : ''}</div>)}
                  </details>
                )}
                <Reply text={item.content} />
                {item.duration ? <span className="m-meta">{item.duration} s</span> : null}
              </div>
            )
        ))}

        {pending.map(item => (
          <div key={item.id} className="m-approval">
            <strong><i className="fa-solid fa-shield-halved"></i> {item.title}</strong>
            {item.command && <pre>{item.command}</pre>}
            {item.details && <pre>{item.details}</pre>}
            {(item.files || []).map(file => (
              <details key={file.file}>
                <summary>{file.file}</summary>
                <pre>{String(file.diff || '').slice(0, 4000)}</pre>
              </details>
            ))}
            <div className="agents-row">
              <button type="button" className="agents-small agents-danger" onClick={() => answer(item.id, 'deny')}>{tr('Deny')}</button>
              <span className="rail-spacer"></span>
              <button type="button" className="agents-run" onClick={() => answer(item.id, 'approve')}><i className="fa-solid fa-check"></i> {tr('Approve')}</button>
            </div>
          </div>
        ))}

        {!loading && remote && (
          <>
            <div className="m-bubble m-user">{remote.message}</div>
            {remote.steers.map((content, i) => <div key={i} className="m-bubble m-user">{content}</div>)}
          </>
        )}

        {busy && shown && (
          <div className="m-live">
            {shown.steps.length > 0 && (
              <div className="m-live-steps">
                {shown.steps.slice(-4).map((step, i) => (
                  <span key={i} className={`m-live-step m-${step.status || 'running'}`}>
                    <i className={step.status === 'running' ? 'fa-solid fa-spinner fa-spin' : step.status === 'error' ? 'fa-solid fa-xmark' : 'fa-solid fa-check'}></i> {step.tool}{step.file ? ` · ${step.file}` : ''}
                  </span>
                ))}
              </div>
            )}
            {shown.thoughts && <button type="button" className="m-live-thoughts" onClick={() => setReading(true)}>{shown.thoughts.slice(-2000)}</button>}
            <div className="m-live-status">
              <span className="chat-typing"><span></span><span></span><span></span></span>
              {(loading && live.status) || tr('Working')}
              {shown.speed > 0 && <em>{shown.speed.toFixed(0)} tok/s</em>}
            </div>
          </div>
        )}

        {notice && <div className="chat-bubble chat-error"><i className="fa-solid fa-circle-exclamation"></i> {notice}</div>}
      </div>

      <div className="m-input">
        <textarea
          rows="1"
          value={text}
          placeholder={busy ? tr('Add something while it works...') : tr('Message Sneo...')}
          onChange={(e) => setText(e.target.value)}
        />
        {busy && <button type="button" className="m-send m-stop" title={tr('Stop')} onClick={stop}><i className="fa-solid fa-stop"></i></button>}
        <button type="button" className="m-send" title={tr('Send')} disabled={!text.trim()} onClick={send}><i className="fa-solid fa-arrow-up"></i></button>
      </div>
    </div>
  );
}
