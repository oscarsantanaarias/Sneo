import { makeProject, waitFor, writeSettings } from './setup.js';
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import http from 'http';
import path from 'path';
import express from 'express';
import { startModel } from './mockModel.js';
import { readSettings, startData } from '../storage.js';
import router from '../routes.js';
import { queueFor } from '../runs.js';

let model = null;
let server = null;
let base = '';

const openStream = (body) => {
  const stop = new AbortController();
  const events = [];
  const waiters = [];
  const response = fetch(`${base}/api/chat/stream`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({project: 'site', accessMode: 'auto', history: [], ...body}),
    signal: stop.signal
  });

  const reading = response.then(async (res) => {
    if(!res.ok){
      return {status: res.status, body: await res.json()};
    }

    const decoder = new TextDecoder();
    let buffer = '';

    try {
      for await (const chunk of res.body){
        buffer += decoder.decode(chunk, {stream: true});
        const parts = buffer.split('\n\n');
        buffer = parts.pop();

        for(const part of parts){
          const line = part.split('\n').find(item => item.startsWith('data: '));

          if(line){
            events.push(JSON.parse(line.slice(6)));
            waiters.forEach(check => check());
          }
        }
      }
    } catch(e) {
      return {status: res.status, aborted: true};
    }

    return {status: res.status};
  }).catch(() => ({aborted: true}));

  return {
    events,
    reading,
    stop: () => stop.abort(),
    until: (type) => new Promise(resolve => {
      const check = () => {
        const found = events.find(item => item.type === type);

        if(found){
          resolve(found);
        }
      };

      waiters.push(check);
      check();
    })
  };
};

before(async () => {
  model = await startModel();
  writeSettings({providerBaseUrl: model.url});
  await startData();
  makeProject('site', {'notes.txt': 'hello'});

  const app = express();
  app.use(express.json({limit: '5mb'}));
  app.use('/api', router);
  server = http.createServer(app);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${server.address().port}`;
});

after(async () => {
  server.closeAllConnections?.();
  await new Promise(resolve => server.close(resolve));
  await model.close();
});

test('settings accept the new modes, migrate old ones and keep allowNetwork', async () => {
  const put = async (body) => {
    const res = await fetch(`${base}/api/settings`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    return {status: res.status, body: await res.json()};
  };

  assert.equal((await put({accessMode: 'plan', allowNetwork: true})).body.settings.accessMode, 'plan');
  assert.equal((await readSettings()).allowNetwork, true);
  assert.equal((await put({accessMode: 'full'})).body.settings.accessMode, 'auto');
  assert.equal((await put({accessMode: 'ask'})).body.settings.accessMode, 'manual');
  assert.equal((await readSettings()).allowNetwork, true);
  assert.equal((await put({accessMode: 'yolo'})).status, 400);
  assert.equal((await put({allowNetwork: 'yes'})).status, 400);
  assert.equal((await put({allowNetwork: false})).body.settings.allowNetwork, false);

  writeSettings({providerBaseUrl: model.url});
});

test('one run at a time: the next waits with its position, the queue cap answers 429', async () => {
  let release = null;
  const hold = new Promise(resolve => {
    release = resolve;
  });

  model.reset([(body, index) => index === 0 ? {content: 'first run finished', wait: hold} : {content: 'second run finished'}]);

  const first = openStream({chatId: 'queue-a', message: 'hello one'});
  assert.ok(await waitFor(() => model.state.requests.length === 1));

  const second = openStream({chatId: 'queue-b', message: 'hello two'});
  const queued = await second.until('queued');
  assert.equal(queued.position, 1);

  const third = await fetch(`${base}/api/chat/stream`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({chatId: 'queue-c', message: 'hello three', project: 'site'})
  });
  const refused = await third.json();

  assert.equal(third.status, 429);
  assert.equal(third.headers.get('retry-after'), '30');
  assert.ok(/busy/.test(refused.message));

  release();
  const firstDone = await first.until('done');
  assert.ok(firstDone.message.includes('first run finished'));

  const secondDone = await second.until('done');
  assert.ok(secondDone.message.includes('second run finished'));
  assert.equal(model.state.requests.length, 2);
});

test('a queued run can be stopped before it starts', async () => {
  let release = null;
  const hold = new Promise(resolve => {
    release = resolve;
  });

  model.reset([(body, index) => index === 0 ? {content: 'holder done', wait: hold} : {content: 'should not run'}]);

  const holder = openStream({chatId: 'stop-a', message: 'hold the engine'});
  assert.ok(await waitFor(() => model.state.requests.length === 1));

  const waiting = openStream({chatId: 'stop-b', message: 'wait in line'});
  await waiting.until('queued');

  const stopRes = await fetch(`${base}/api/chat/stop`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chatId: 'stop-b'})});
  const stopped = await waiting.until('done');

  assert.equal((await stopRes.json()).stopped, true);
  assert.equal(stopped.stopped, true);
  assert.ok(/before it started/.test(stopped.message));

  release();
  await holder.until('done');
  assert.equal(model.state.requests.length, 1);
});

test('closing the connection cancels the run and frees the engine', async () => {
  model.reset([(body, index) => index === 0 ? {content: 'never seen', wait: new Promise(() => {})} : {content: 'next one runs'}]);

  const gone = openStream({chatId: 'drop-a', message: 'start and leave'});
  assert.ok(await waitFor(() => model.state.requests.length === 1));

  gone.stop();
  assert.ok(await waitFor(() => model.state.closed === 1));

  const settings = await readSettings();
  assert.ok(await waitFor(() => !queueFor(settings.providerBaseUrl).busy));

  const next = openStream({chatId: 'drop-b', message: 'are you free'});
  const done = await next.until('done');

  assert.ok(done.message.includes('next one runs'));
});

test('a second request for a chat that is already working is refused', async () => {
  let release = null;
  const hold = new Promise(resolve => {
    release = resolve;
  });

  model.reset([(body, index) => index === 0 ? {content: 'busy chat done', wait: hold} : {content: 'other'}]);

  const running = openStream({chatId: 'twice', message: 'first'});
  assert.ok(await waitFor(() => model.state.requests.length === 1));

  const again = await fetch(`${base}/api/chat/stream`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({chatId: 'twice', message: 'second', project: 'site'})
  });

  assert.equal(again.status, 409);
  release();
  await running.until('done');
});

const post = async (url, body) => await (await fetch(`${base}/api${url}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})).json();
const text = (body) => JSON.stringify(body.messages || []);

test('a message written during the last answer is read before finishing', async () => {
  let release = null;
  const hold = new Promise(resolve => { release = resolve; });
  model.reset([(body, index) => index === 0 ? {content: 'The first answer.', wait: hold} : {content: 'I read the second message.'}]);

  const run = openStream({chatId: 'late', message: 'hello'});
  assert.ok(await waitFor(() => model.state.requests.length === 1));
  assert.equal((await post('/chat/steer', {chatId: 'late', message: 'one more thing'})).queued, true);
  release();

  const done = await run.until('done');
  assert.ok(model.state.requests.length >= 2);
  assert.match(text(model.state.requests[1]), /one more thing/);
  assert.match(done.message, /The first answer\.[\s\S]*I read the second message\./);
  assert.deepEqual(done.unread, []);
  await run.reading;
  assert.equal((await post('/chat/steer', {chatId: 'late', message: 'too late'})).active, false);
});

const startTeam = async (chatId) => {
  const never = new Promise(() => {});
  const plan = JSON.stringify(['One', 'Two', 'Three', 'Four'].map(role => ({role, goal: `goal of ${role}`})));
  model.reset([(body) => {
    const all = text(body);
    if(all.includes('You are the planner')) return {content: plan};
    if(all.includes('You are subagent')) return all.includes('[User message]') ? {content: 'Read it.'} : {wait: never};
    if(/The user wrote a new message|The user stopped the agents/.test(all)) return {content: 'Stopped the team.'};
    return {calls: [{name: 'orchestrate', args: {project: 'site', task: 'big work', mode: 'research'}}]};
  }]);
  const run = openStream({chatId, message: 'do the big work with agents'});
  const working = () => [...new Map(run.events.filter(item => item.type === 'subagent').map(item => [item.subagent.id, item.subagent])).values()];
  assert.ok(await waitFor(() => working().filter(item => item.step === 'Thinking...').length === 3));
  return {run, working};
};

test('stopping every agent stops them and does not start others', async () => {
  const {run, working} = await startTeam('team-stop');

  for(const item of working()){
    assert.equal((await post('/chat/subagent/stop', {chatId: 'team-stop', subagentId: item.id})).stopped, true);
  }

  const done = await run.until('done');
  assert.equal(done.message, 'Stopped the team.');
  assert.deepEqual(working().map(item => item.status), ['stopped', 'stopped', 'stopped']);
  assert.equal(model.state.requests.some(item => text(item).includes('You are subagent') && text(item).includes('goal of Four')), false);
});

test('a chat message stops the agents and the main one reads it', async () => {
  const {run, working} = await startTeam('team-steer');
  assert.equal((await post('/chat/steer', {chatId: 'team-steer', message: 'Do it yourself'})).queued, true);

  const done = await run.until('done');
  assert.equal(done.message, 'Stopped the team.');
  assert.equal(working().every(item => item.status === 'stopped'), true);
  assert.match(text(model.state.requests.at(-1)), /Do it yourself/);
});

test('a long chat is sent in pieces and saving a piece keeps the rest', async () => {
  const json = answer => answer.json();
  const call = (path, method = 'GET', body) => fetch(`${base}/api${path}`, {method, headers: {'Content-Type': 'application/json'}, body: body && JSON.stringify(body)}).then(json);
  const {chat} = await call('/chats', 'POST', {title: 'long'});
  const all = Array.from({length: 75}, (_, i) => i % 2
    ? {role: 'assistant', content: `answer ${i}`, steps: [`step ${i}`], usage: {inputTokens: 1, outputTokens: 2}}
    : {role: 'user', content: `question ${i}`});
  await call(`/chats/${chat.id}`, 'PUT', {messages: all});

  const list = (await call('/chats?last=30')).chats;
  assert.equal(list[0].messages.length, 30);
  assert.equal(list.slice(1).some(item => item.messages), false);

  const end = (await call(`/chats/${chat.id}?last=30`)).chat;
  assert.equal(end.older, 45);
  assert.equal(end.olderUsage.received, 44);
  assert.deepEqual(end.messages, all.slice(45));
  const middle = (await call(`/chats/${chat.id}?last=30&before=45`)).chat;
  const first = (await call(`/chats/${chat.id}?last=30&before=15`)).chat;
  assert.equal(first.older, 0);
  assert.deepEqual([...first.messages, ...middle.messages, ...end.messages], all);

  // el modelo lee el chat entero aunque la app solo tenga el final
  model.reset([{content: 'The new answer.'}]);
  const run = openStream({chatId: chat.id, message: 'and now', history: end.messages.map(({role, content}) => ({role, content})), older: end.older});
  await run.until('done');
  await run.reading;
  assert.match(text(model.state.requests[0]), /question 44/);
  const kept = (await call('/chats')).chats.find(item => item.id === chat.id).messages;
  assert.equal(kept.length, 77);
  assert.deepEqual(kept.slice(0, 45), all.slice(0, 45));

  await call(`/chats/${chat.id}`, 'PUT', {messages: [...end.messages, {role: 'user', content: 'and now'}, {role: 'assistant', content: 'The new answer.'}], older: end.older});
  const saved = (await call('/chats')).chats.find(item => item.id === chat.id).messages;
  assert.deepEqual(saved.slice(0, 75), all);
  assert.equal(saved.length, 77);
});

test('a project image is served as an image and nothing else is', async () => {
  const dir = makeProject('pictures', {'notes.txt': 'hello', 'draw.svg': '<svg></svg>'});
  const bytes = Buffer.from('89504e470d0a1a0a00ff', 'hex');
  fs.writeFileSync(path.join(dir, 'shot.png'), bytes);
  const get = (file) => fetch(`${base}/api/projects/pictures/image?path=${encodeURIComponent(file)}`);

  const res = await get('shot.png');
  assert.equal(res.headers.get('content-type'), 'image/png');
  assert.deepEqual(Buffer.from(await res.arrayBuffer()), bytes);
  assert.equal((await get('notes.txt')).status, 415);
  assert.equal((await get('draw.svg')).status, 415);
  assert.equal((await get('gone.png')).status, 404);
  assert.equal((await get('../../outside.png')).status, 500);
});

test('deleting a question takes its answer and nothing else', async () => {
  const api = async (url, method, body) => {
    const res = await fetch(`${base}/api${url}`, {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    return {status: res.status, body: await res.json()};
  };
  const {chat} = (await api('/chats', 'POST', {title: 'secret one'})).body;
  const say = (role, content, more) => ({role, content, ...more});
  await api(`/chats/${chat.id}`, 'PUT', {messages: [say('assistant', 'hello'), say('user', 'secret one'), say('assistant', 'part'), say('user', 'also this', {steer: true}), say('assistant', 'done'), say('user', 'two'), say('assistant', 'answer two')]});

  assert.equal((await api(`/chats/${chat.id}/messages/1`, 'DELETE', {content: 'other text'})).status, 409);
  assert.equal((await api(`/chats/${chat.id}/messages/2`, 'DELETE', {content: 'part'})).status, 409);
  assert.equal((await api(`/chats/${chat.id}/messages/1`, 'DELETE', {content: 'secret one'})).body.count, 4);
  assert.equal((await api(`/chats/${chat.id}/messages/1`, 'DELETE', {content: 'two'})).body.count, 2);

  const saved = await (await fetch(`${base}/api/chats/${chat.id}`)).json();
  assert.deepEqual(saved.chat.messages.map(item => item.content), ['hello']);
  assert.equal(saved.chat.title, 'New chat');
});

test('the old step limits of 7 and 50 no longer cut a task', async () => {
  for(const [saved, steps] of [[7, 200], [50, 200], [undefined, 200], [8, 8], [120, 120], [9000, 500]]){
    writeSettings({maxToolLoops: saved});
    assert.equal((await readSettings()).maxToolLoops, steps);
  }

  writeSettings();
});
