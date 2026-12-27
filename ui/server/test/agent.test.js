import { makeProject, projectsDir, testRoot, writeSettings } from './setup.js';
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import net from 'net';
import path from 'path';
import { startModel } from './mockModel.js';
import { startData } from '../storage.js';
import { getAgentAnswer } from '../agents.js';
import { answerApproval } from '../runs.js';
import { summaryHeader } from '../fit.js';

let model = null;

const pagePiece = [
  'Here is your page:',
  '```html',
  '<!doctype html>',
  '<html><head><link rel="stylesheet" href="style.css"></head>',
  '<body><h1>Sweet Bakery</h1><p>Fresh bread every day.</p></body></html>',
  '```',
  'And the styles:',
  '```css',
  'body { font-family: sans-serif; background: #fdf6ec; color: #3b2a1a; }',
  'h1 { color: #b5651d; }',
  '```'
].join('\n');

const ask = async (message, mode, extra = {}) => {
  const events = [];
  const result = await getAgentAnswer({
    message,
    history: [],
    project: 'site',
    ...extra,
    mode,
    onEvent: (event) => {
      events.push(event);
      extra.onEvent?.(event);
    }
  });

  return {result, events};
};

const pendingItems = () => JSON.parse(fs.readFileSync(path.join(testRoot, 'data', 'pending-actions.json'), 'utf8')).items;

before(async () => {
  model = await startModel();
  writeSettings({providerBaseUrl: model.url});
  await startData();
  makeProject('site', {'notes.txt': 'hello from the notes'});
});

after(async () => {
  await model.close();
});

test('every native tool call gets its own result, paired by id and in order', async () => {
  model.reset([
    {calls: [{id: 'call_alpha', name: 'read_file', args: {file: 'notes.txt'}}, {id: 'call_beta', name: 'list_files', args: {}}]},
    {content: 'The notes say hello and the project has one file.'}
  ]);

  const {result} = await ask('Look at the project and summarize it', 'auto');
  const second = model.state.requests[1].messages;
  const at = second.findIndex(item => item.role === 'assistant' && item.tool_calls?.length === 2);

  assert.equal(model.state.requests.length, 2);
  assert.ok(at > 0);
  assert.deepEqual(second[at].tool_calls.map(item => item.id), ['call_alpha', 'call_beta']);
  assert.equal(second[at + 1].role, 'tool');
  assert.equal(second[at + 1].tool_call_id, 'call_alpha');
  assert.ok(second[at + 1].content.includes('hello from the notes'));
  assert.equal(second[at + 2].role, 'tool');
  assert.equal(second[at + 2].tool_call_id, 'call_beta');
  assert.ok(result.answer.includes('The notes say hello'));
  assert.equal(result.mode, 'auto');
});

test('plan mode offers no writing tools and refuses a write anyway', async () => {
  model.reset([
    {calls: [{id: 'w1', name: 'write_file', args: {file: 'landing.html', content: '<h1>x</h1>'}}]},
    {content: 'Plan:\n1. Create landing.html with a hero.\n2. Add style.css with the colors.\n3. Open it with visual_check.'}
  ]);

  const {result} = await ask('Make a landing page for this project', 'plan');
  const offered = model.state.requests[0].tools.map(item => item.function.name);
  const toolMessage = model.state.requests[1].messages.find(item => item.role === 'tool');

  assert.ok(!offered.includes('write_file'));
  assert.ok(!offered.includes('delete_path'));
  assert.ok(!offered.includes('terminal_start'));
  assert.ok(offered.includes('read_file'));
  assert.ok(offered.includes('run_command'));
  assert.ok(toolMessage.content.includes('Plan mode is read-only'));
  assert.equal(fs.existsSync(path.join(projectsDir, 'site', 'landing.html')), false);
  assert.ok(result.answer.includes('1. Create landing.html'));
  assert.ok(model.state.requests[0].messages.at(-1).content.includes('PERMISSION MODE: Plan'));
});

test('manual mode waits for approval on changes but not on read-only commands', async () => {
  const approvals = [];

  model.reset([
    {calls: [{id: 'm1', name: 'write_file', args: {file: 'footer.html', content: '<footer>made by hand</footer>'}}]},
    {calls: [{id: 'm2', name: 'run_command', args: {command: 'dir'}}]},
    {calls: [{id: 'm3', name: 'run_command', args: {command: 'npm install left-pad'}}]},
    {content: 'I added footer.html and listed the folder; the install was not allowed.'}
  ]);

  const {result} = await ask('Add a footer file to this project', 'manual', {
    onEvent: (event) => {
      if(event.type !== 'approval'){
        return;
      }

      approvals.push(event.item);
      setTimeout(() => answerApproval(event.item.id, event.item.type === 'patch' ? 'approved' : 'denied'), 20);
    }
  });

  const messages = model.state.requests[3].messages;
  const denied = messages.find(item => item.tool_call_id === 'm3');
  const listed = messages.find(item => item.tool_call_id === 'm2');

  assert.equal(approvals.length, 2);
  assert.equal(approvals[0].type, 'patch');
  assert.equal(approvals[1].type, 'command');
  assert.equal(approvals[1].title, 'Run npm install left-pad');
  assert.equal(fs.readFileSync(path.join(projectsDir, 'site', 'footer.html'), 'utf8'), '<footer>made by hand</footer>');
  assert.ok(listed.content.includes('notes.txt'));
  assert.ok(denied.content.includes('denied'));
  assert.ok(pendingItems().some(item => item.type === 'patch' && item.files?.[0]?.file === 'footer.html'));
  assert.ok(result.answer.length > 0);
});

test('a page pasted in the chat ends as real files in auto mode', async () => {
  makeProject('bakery');
  model.reset([{content: pagePiece}]);

  const {result, events} = await ask('In this project create a page for my bakery', 'auto', {project: 'bakery'});
  const folder = path.join(projectsDir, 'bakery');

  assert.equal(model.state.requests.length, 3);
  assert.equal(model.state.requests[1].messages[0].content, model.state.requests[0].messages[0].content);
  assert.equal(model.state.requests[2].messages[0].content, model.state.requests[0].messages[0].content);
  assert.ok(model.state.requests[1].messages.at(-1).content.includes('did not write any file'));
  assert.ok(fs.readFileSync(path.join(folder, 'index.html'), 'utf8').includes('Sweet Bakery'));
  assert.ok(fs.readFileSync(path.join(folder, 'style.css'), 'utf8').includes('#fdf6ec'));
  assert.ok(result.answer.includes('Files written to "bakery"'));
  assert.ok(result.answer.includes('`index.html`'));
  assert.ok(result.answer.includes('`style.css`'));
  assert.ok(!result.answer.includes('<h1>Sweet Bakery</h1>'));
  assert.ok(events.some(event => event.type === 'files'));
});

test('the same reply in manual mode queues the files for approval', async () => {
  makeProject('bakery-manual');
  model.reset([{content: pagePiece}]);

  const {result} = await ask('In this project create a page for my bakery', 'manual', {project: 'bakery-manual'});
  const folder = path.join(projectsDir, 'bakery-manual');
  const queued = pendingItems().filter(item => item.project === 'bakery-manual' && item.status === 'pending');

  assert.equal(fs.existsSync(path.join(folder, 'index.html')), false);
  assert.equal(fs.existsSync(path.join(folder, 'style.css')), false);
  assert.deepEqual(queued.map(item => item.files[0].file).sort(), ['index.html', 'style.css']);
  assert.ok(queued[0].files[0].newContent.length > 20);
  assert.ok(result.answer.includes('waiting for your approval'));
});

test('the same reply in plan mode writes nothing and says so', async () => {
  makeProject('bakery-plan');
  model.reset([{content: pagePiece}]);

  const {result} = await ask('In this project create a page for my bakery', 'plan', {project: 'bakery-plan'});

  assert.equal(model.state.requests.length, 1);
  assert.deepEqual(fs.readdirSync(path.join(projectsDir, 'bakery-plan')), []);
  assert.ok(result.answer.includes('Plan mode is read-only, so nothing was written'));
  assert.ok(result.answer.includes('`index.html`'));
});

test('a plain question with code in the answer writes nothing', async () => {
  const before = fs.readdirSync(path.join(projectsDir, 'site')).sort();
  model.reset([{content: 'A grid splits the page into rows and columns:\n```css\n.layout { display: grid; grid-template-columns: 1fr 3fr; gap: 16px; }\n```'}]);

  const {result} = await ask('How does a CSS grid layout work?', 'auto');

  assert.equal(model.state.requests.length, 1);
  assert.deepEqual(fs.readdirSync(path.join(projectsDir, 'site')).sort(), before);
  assert.ok(result.answer.includes('display: grid'));
});

test('searches that find nothing stop the run with a plain sentence', async () => {
  model.reset([(body, index) => body.tools
    ? {calls: [{name: 'grep', args: {query: `missing-${index}`}}]}
    : {content: ''}]);

  const {result} = await ask('Find where the payment gateway is configured', 'auto');
  const greps = result.tools.filter(item => item.tool === 'grep');
  const redirected = model.state.requests.some(request => request.messages.some(item => item.role === 'tool' && item.content.includes('[SNEO]')));

  assert.equal(greps.length, 4);
  assert.ok(redirected);
  assert.ok(result.answer.includes('searches found nothing'));
  assert.equal(result.guard, 'searches-failed');
});

test('an empty reply never ends the run silently', async () => {
  model.reset([{content: ''}]);

  const {result} = await ask('hello there', 'auto');

  assert.ok(result.answer.trim().length > 20);
});

test('a window smaller than the system prompt still gets an answer', async () => {
  writeSettings({providerBaseUrl: model.url, numCtx: 8192});
  model.reset([{content: 'Small window answer.'}]);

  const {result, events} = await ask('hello there, small window', 'auto');

  assert.equal(model.state.requests.length, 1);
  assert.ok(result.answer.includes('Small window answer.'));
  assert.ok(events.some(event => event.type === 'tool' && /do not fit the context window/.test(event.tool)));
  writeSettings({providerBaseUrl: model.url});
});

test('a long history is summarized once and the summary is reused next turn', async () => {
  writeSettings({providerBaseUrl: model.url, numCtx: 32768});
  model.reset([(body) => body.messages[0].content.startsWith('You condense')
    ? {content: 'Earlier the user and the agent discussed eight big files.'}
    : {content: 'Here is the answer after the summary.'}]);

  const history = [];

  for(let i = 0; i < 10; i++){
    history.push({role: 'user', content: `question ${i} `.repeat(1200)});
    history.push({role: 'assistant', content: `answer ${i} `.repeat(800)});
  }

  const first = await ask('What did we decide about the cache?', 'auto', {history});
  const summarizer = model.state.requests[0];
  const main = model.state.requests.find(request => !request.messages[0].content.startsWith('You condense'));

  assert.ok(summarizer.messages[0].content.startsWith('You condense'));
  assert.equal(summarizer.tools, undefined);
  assert.equal(model.state.requests.at(-1), main);
  assert.ok(main.messages[1].content.startsWith(summaryHeader));
  assert.ok(first.result.memo.count > 0);
  assert.ok(first.result.memo.text.includes('eight big files'));

  model.reset([{content: 'Plain answer.'}]);
  await ask('What did we decide about the cache?', 'auto', {history: []});
  const freshSystem = model.state.requests[0].messages[0].content;

  assert.equal(main.messages[0].content, freshSystem);

  model.reset([{content: 'Answer that reuses the summary.'}]);
  await ask('And what about the build?', 'auto', {history, memo: first.result.memo, ratio: first.result.ratio});

  assert.equal(model.state.requests.length, 1);
  assert.equal(model.state.requests[0].messages[0].content, freshSystem);
  assert.ok(model.state.requests[0].messages[1].content.startsWith(summaryHeader));
  writeSettings({providerBaseUrl: model.url});
});

test('a targeted repair offers patches and blocks an attempted overwrite', async () => {
  makeProject('focused', {'a.js': 'let a = 1;\nlet b = 2;\nlet c = 3;'});
  model.reset([
    {calls: [{id: 'bad', name: 'write_file', args: {file: 'a.js', content: 'unrelated replacement'}}]},
    {calls: [{id: 'ok', name: 'replace_in_file', args: {file: 'a.js', search: 'b = 2', replace: 'b = 4'}}]},
    {content: 'Updated the value.'}
  ]);
  await ask('Corrige el bug en a.js', 'auto', {project: 'focused'});
  const names = model.state.requests[0].tools.map(t => t.function.name);
  assert.ok(names.includes('replace_in_file') && !names.includes('write_file'));
  assert.equal(fs.readFileSync(path.join(projectsDir, 'focused', 'a.js'), 'utf8'), 'let a = 1;\nlet b = 4;\nlet c = 3;');
  model.reset([{content: 'Ready.'}]);
  await ask('Fix the design and rewrite the entire file', 'auto', {project: 'focused'});
  assert.ok(model.state.requests[0].tools.some(t => t.function.name === 'write_file'));
});

test('a folder asked with a question mark is created without it', async () => {
  model.reset([{content: 'Done.'}]);
  await ask('Can you create a folder named  fotos35?', 'auto');
  assert.ok(fs.existsSync(path.join(projectsDir, 'site', 'fotos35')));
});

test('a folder without a name or with a bad one is an error, never a success', async () => {
  model.reset([
    {calls: [{id: 'c1', name: 'create_folder', args: {}}]},
    {calls: [{id: 'c2', name: 'create_folder', args: {name: 'con_nombre'}}]},
    {content: 'Done.'}
  ]);
  const {result} = await ask('organize the project please', 'auto');
  const made = result.tools.filter(item => item.tool === 'create_folder');
  assert.match(made[0].result.error, /name is missing/);
  assert.ok(fs.existsSync(path.join(projectsDir, 'site', 'con_nombre')));

  if(process.platform === 'win32'){
    model.reset([{calls: [{id: 'c3', name: 'create_folder', args: {folder: 'mal?'}}]}, {content: 'Done.'}]);
    const bad = await ask('organize the project please', 'auto');
    assert.match(bad.result.tools.find(item => item.tool === 'create_folder').result.error, /does not allow/);
  }
});

test('a tool asked at the end of the thinking runs and does not stay as text', async () => {
  model.reset([
    {reasoning: 'I need the folder.\n<tool_call>\n<function=create_folder>\n<parameter=folder>\npensada\n</parameter>\n</function>\n</tool_call>'},
    {content: 'Done.'}
  ]);
  const {result} = await ask('organize the project please', 'auto');
  assert.ok(fs.existsSync(path.join(projectsDir, 'site', 'pensada')));
  assert.ok(!JSON.stringify(result.thoughts).includes('<tool_call>'));
});

test('a page put in the file name or without content writes nothing and says why', async () => {
  const page = '<!DOCTYPE html>\n<html>' + '<p>x</p>\n'.repeat(900) + '</html>';
  model.reset([
    {calls: [{id: 'w1', name: 'write_file', args: {file: page}}]},
    {calls: [{id: 'w2', name: 'write_file', args: {file: 'vacio.html'}}]},
    {calls: [{id: 'w3', name: 'write_file', args: {file: 'bien/pagina.html', content: page}}]},
    {content: 'Done.'}
  ]);
  const {result} = await ask('organize the project please', 'auto');
  const errors = result.tools.filter(item => item.result?.error).map(item => JSON.stringify(item.result));
  assert.equal(errors.length, 2);
  assert.match(errors[0], /only its path/);
  assert.ok(errors[0].length < 600);
  assert.match(errors[1], /content.* is missing/);
  assert.ok(!fs.existsSync(path.join(projectsDir, 'site', 'vacio.html')));
  assert.equal(fs.readFileSync(path.join(projectsDir, 'site', 'bien', 'pagina.html'), 'utf8'), page);
});

test('a write cut at the output limit is not saved half done', async () => {
  model.reset([
    {calls: [{id: 'k1', name: 'write_file', args: {file: 'cortada.html', content: '<html><body>half'}}], finish: 'length'},
    {content: 'Done.'}
  ]);
  const {result} = await ask('organize the project please', 'auto');
  assert.match(JSON.stringify(result.tools), /cut at the output limit/);
  assert.ok(!fs.existsSync(path.join(projectsDir, 'site', 'cortada.html')));
  assert.match(JSON.stringify(model.state.requests.at(-1).messages), /at most 150 lines per call/);
});

test('a rebuild goes on by itself past the steps limit until no function is left', async () => {
  // ida de mentira: cinco funciones, cada una llama a la siguiente
  const names = ['main', 'load', 'step', 'draw', 'quit'];
  const one = i => ({name: names[i], address: `40100${i}`});
  const answers = command => {
    if(command === 'START') return {bits: 32, file: 'a.exe', main: [one(0)]};
    if(command === 'LIBS') return {library: 0, functions: 5};
    const i = Number(command.trim().slice(-1));
    return {...one(i), code: 'int f()\n{\n  return x();\n}', calls: names[i + 1] ? [one(i + 1)] : [], indirect: [], taken: [], vtables: [], asm: [], strings: []};
  };
  const ida = net.createServer(socket => socket.on('error', () => {}).once('data', data => socket.end(JSON.stringify({ok: true, ...answers(String(data).trim())}) + '\n')));
  await new Promise(done => ida.listen(0, '127.0.0.1', done));
  const folder = makeProject('game');

  try{
    writeSettings({providerBaseUrl: model.url, idaPort: ida.address().port});
    const re = (action, more = {}) => ({calls: [{name: 're_rebuild', args: {action, ...more}}]});
    const steps = [re('start')];
    names.forEach((name, i) => {
      steps.push(re('next'));
      steps.push({calls: [{name: 'write_file', args: {file: `${name}.cpp`, content: `int ${name}(){ int x = 1; x++; return x; }`}}]});
      if(i === 1) steps.push({calls: [{name: 'write_file', args: {file: 'early.cpp', content: 'int b;'}}]});
      steps.push(re('written', {name, file: `${name}.cpp`}), {content: `I finished ${name}. Do you want me to continue?`});
    });
    model.reset([...steps, {content: 'All five are done.'}]);
    const {result} = await ask('rebuild the game from IDA', 'auto', {project: 'game'});
    const map = JSON.parse(fs.readFileSync(path.join(folder, 'rebuild.json'), 'utf8'));
    assert.deepEqual(names.map(name => map.functions[name]?.state), names.map(() => 'written'), JSON.stringify(result.tools.map(item => item.result?.error).filter(Boolean)));
    assert.ok(!fs.existsSync(path.join(folder, 'early.cpp')));
    assert.match(JSON.stringify(model.state.requests.at(-1).messages), /4 of 5 known functions are done/);

    // mira y mira sin escribir: se le avisa
    const pending = JSON.stringify({...map, active: '', functions: {...map.functions, quit: {...map.functions.quit, state: 'pending'}}});
    fs.writeFileSync(path.join(folder, 'rebuild.json'), pending);
    model.reset([re('next'), {calls: Array.from({length: 6}, (_, i) => ({name: 'read_file', args: {file: `${names[i % 4]}.cpp`}}))}, {content: 'I cannot go on.'}]);
    await ask('rebuild the game from IDA', 'auto', {project: 'game'});
    assert.match(JSON.stringify(model.state.requests.at(-1).messages), /6 steps without writing anything/);

    // sin avanzar no insiste para siempre
    fs.writeFileSync(path.join(folder, 'rebuild.json'), pending);
    model.reset([re('next'), {content: 'I cannot go on.'}]);
    await ask('rebuild the game from IDA', 'auto', {project: 'game'});
    assert.equal(model.state.requests.length, 5);
  }finally{
    writeSettings({providerBaseUrl: model.url});
    ida.close();
  }
});
