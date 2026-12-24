import crypto from 'crypto';
import fs from 'fs/promises';
import path from 'path';
import { askClaude, claudeModels } from './claude.js';
import { askClaudeCode, claudeCodeModels } from './claudecode.js';
import { askAntigravity } from './antigravity.js';
import { paths } from './config.js';
import { askPlain } from './model.js';
import { cleanText } from './storage.js';
import { getProjectPath } from './projects.js';

const routesFile = () => path.join(paths.dataDir, 'agent-routes.json');
const agentsFile = () => path.join(paths.dataDir, 'agent-chat.json');

// una ruta es un proveedor con su modelo: el motor de esta pc, un segundo motor local, claude o cualquier api de chat estilo openai
export const routePresets = [
  {kind: 'local', name: 'Sneo (this PC)', baseUrl: 'http://127.0.0.1:8000/v1', model: '', parallel: 1},
  {kind: 'local', name: 'Sneo second engine', baseUrl: 'http://127.0.0.1:8001/v1', model: '', parallel: 1},
  {kind: 'claude', name: 'Claude', baseUrl: '', model: 'claude-opus-5-5', parallel: 4},
  {kind: 'openai', name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: '', parallel: 4},
  {kind: 'openai', name: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1', model: '', parallel: 4},
  {kind: 'openai', name: 'OpenRouter', baseUrl: 'https://openrouter.ai/api/v1', model: '', parallel: 4},
  {kind: 'claudecode', name: 'Claude Code (your subscription)', baseUrl: '', model: '', parallel: 1},
  {kind: 'openai', name: 'Gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', model: 'gemini-flash-latest', parallel: 4},
  {kind: 'agy', name: 'Antigravity (your Google account)', baseUrl: '', model: '', parallel: 1}
];

const cleanRoute = (item, kept = {}) => {
  const kind = ['local', 'claude', 'claudecode', 'agy', 'openai'].includes(item?.kind) ? item.kind : 'openai';
  const key = item?.apiKey === '***' ? kept.apiKey || '' : cleanText(item?.apiKey);
  const account = kind === 'claudecode' || kind === 'agy';

  return {
    id: cleanText(item?.id) || crypto.randomUUID(),
    kind,
    name: cleanText(item?.name).slice(0, 60) || 'Route',
    baseUrl: kind === 'claude' || account ? '' : cleanText(item?.baseUrl).replace(/\/+$/, ''),
    apiKey: kind === 'local' || account ? '' : key,
    model: cleanText(item?.model).slice(0, 120),
    effort: ['low', 'medium', 'high', 'xhigh', 'max'].includes(item?.effort) ? item.effort : 'medium',
    parallel: Math.min(16, Math.max(1, parseInt(item?.parallel, 10) || (kind === 'local' ? 1 : 4)))
  };
};

export const readRoutes = async () => {
  let saved = [];

  try {
    const data = JSON.parse(await fs.readFile(routesFile(), 'utf8'));
    saved = Array.isArray(data.routes) ? data.routes : [];
  } catch(e) {
    saved = [];
  }

  if(saved.length){
    return saved.map(item => cleanRoute(item, item));
  }

  return [cleanRoute({...routePresets[0], id: 'local-main'})];
};

export const maskRoutes = (routes) => routes.map(item => ({...item, apiKey: item.apiKey ? '***' : ''}));

export const saveRoutes = async (list) => {
  const current = await readRoutes();
  const routes = (Array.isArray(list) ? list : []).slice(0, 24).map(item => cleanRoute(item, current.find(old => old.id === item?.id) || {}));
  await fs.mkdir(paths.dataDir, {recursive: true});
  await fs.writeFile(routesFile(), JSON.stringify({routes}, null, 2), 'utf8');
  return routes;
};

export const routeLabel = (route) => route.kind === 'claudecode'
  ? `${route.name} · ${claudeCodeModels.find(item => item.id === route.model)?.name || route.model || 'Default'}`
  : route.kind === 'claude'
  ? `${route.name} · ${claudeModels.find(item => item.id === route.model)?.name || route.model}`
  : route.model ? `${route.name} · ${route.model}` : route.name;

// en esta pc el modelo elegido en la ruta manda: si es el cargado contesta y si es otro se cambia antes
export const ensureLocalModel = async (route, signal) => {
  if(route.kind !== 'local' || !thisPc.test(route.baseUrl || '') || !route.model){
    return;
  }

  const base = route.baseUrl.replace(/\/v1$/, '');
  const state = await fetch(`${base}/api/models`, {signal: AbortSignal.timeout(5000)}).then(answer => answer.json());
  const wanted = (state.models || []).find(item => item.name === route.model || item.path === route.model);

  if(!wanted){
    throw new Error(`${route.model} is not in the models folder of this PC`);
  }

  if(state.currentModel === wanted.path && (state.ready || state.warming)){
    if(state.ready) return;
  } else {
    const answer = await fetch(`${base}/api/models/load`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path: wanted.path})}).then(item => item.json());
    if(answer.success === false) throw new Error(`${wanted.name} did not load`);
  }

  const until = Date.now() + 15 * 60 * 1000;
  while(Date.now() < until){
    if(signal?.aborted) throw new Error('Stopped');
    await new Promise(resolve => setTimeout(resolve, 1000));
    const now = await fetch(`${base}/api/models`, {signal: AbortSignal.timeout(5000)}).then(answer => answer.json()).catch(() => ({}));
    if(now.problem) throw new Error(`${wanted.name} did not load: ${now.problem}`);
    if(now.currentModel === wanted.path && now.ready) return;
    if(now.currentModel && now.currentModel !== wanted.path && !now.warming) throw new Error(`another model was loaded while waiting for ${wanted.name}`);
  }
  throw new Error(`${wanted.name} took too long to load`);
};

const runRoute = async (route, messages, tools, run) => {
  await ensureLocalModel(route, run?.signal);
  if(route.kind === 'claude'){
    return await askClaude(route, messages, tools, run);
  }

  if(route.kind === 'claudecode'){
    return await askClaudeCode(route, messages, tools, run);
  }

  if(route.kind === 'agy'){
    return await askAntigravity(route, messages, tools, run);
  }

  return await askPlain(route, messages, tools, run);
};

// cuantos agentes corren a la vez en cada ruta: las apis aguantan varios y los motores de esta pc se turnan,
// medido con dos modelos cargados: a la vez escriben 25 y 25 tok/s, por turnos 74 y 67
// en tarjetas distintas es al reves: IQ3_XXS en la 3090 y IQ3_S en la 1070 a la vez escriben 61 y 16, mas que de a uno
const busy = new Map();
const thisPc = /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i;
let localTurns = true;

export const setLocalTurns = (value) => {
  localTurns = value !== false;
};

export const slotOf = (route) => route.kind === 'local' && thisPc.test(route.baseUrl || '')
  ? localTurns ? {key: 'this-pc', most: 1} : {key: route.id, most: 1}
  : {key: route.id, most: route.parallel};

const withSlot = async (route, job) => {
  const {key, most} = slotOf(route);
  const slot = busy.get(key) || {running: 0, waiting: []};
  busy.set(key, slot);

  // el lugar pasa directo al que esperaba, asi nadie se cuela entre medio
  if(slot.running >= most){
    await new Promise(resolve => slot.waiting.push(resolve));
  } else {
    slot.running++;
  }

  try {
    return await job();
  } finally {
    const next = slot.waiting.shift();

    if(next){
      next();
    } else {
      slot.running--;
    }
  }
};

export const askRoute = async (route, messages, tools, run) => {
  return await withSlot(route, () => runRoute(route, messages, tools, run));
};

// los agentes de la vista de conversaciones: cada uno con su papel y la ruta del modelo que le contesta,
// tantos como se quiera (el tope solo evita que un archivo roto llene la pantalla)
export const mostAgents = 100;

export const defaultAgents = [
  {id: 'orchestrator', name: 'Orchestrator', focus: 'Task manager · Main agent', route: '', tools: false},
  {id: 'coder', name: 'Coder', focus: 'Code generation · Developer', route: '', tools: true, edits: true},
  {id: 'researcher', name: 'Researcher', focus: 'Research · Information retrieval', route: '', tools: true},
  {id: 'reviewer', name: 'Reviewer', focus: 'Quality control · Testing', route: '', tools: true}
];

export const cleanAgent = (item, i = 0) => ({
  id: cleanText(item?.id).slice(0, 60) || crypto.randomUUID(),
  name: cleanText(item?.name).slice(0, 40) || `Agent ${i + 1}`,
  focus: cleanText(item?.focus).slice(0, 80),
  route: cleanText(item?.route).slice(0, 120),
  tools: item?.tools === true || item?.edits === true || (item?.edits === undefined && cleanText(item?.id) === 'coder'),
  // el coder escribe codigo de entrada y los demas solo si se les prende
  edits: item?.edits === true || (item?.edits === undefined && cleanText(item?.id) === 'coder')
});

export const readAgents = async () => {
  try {
    const data = JSON.parse(await fs.readFile(agentsFile(), 'utf8'));

    // una lista guardada vale aunque este vacia: los agentes por defecto solo aparecen la primera vez
    if(Array.isArray(data.agents)){
      return data.agents.slice(0, mostAgents).map(cleanAgent);
    }
  } catch(e) {
  }

  return defaultAgents.map(cleanAgent);
};

export const saveAgents = async (list) => {
  const agents = (Array.isArray(list) ? list : []).slice(0, mostAgents).map(cleanAgent);
  await fs.mkdir(paths.dataDir, {recursive: true});
  await fs.writeFile(agentsFile(), JSON.stringify({agents}, null, 2), 'utf8');
  return agents;
};

const dropThinking = (text) => String(text || '')
  .replace(/<think>[\s\S]*?<\/think>/gi, '')
  .replace(/<think>[\s\S]*$/gi, '')
  .trim();

// una vuelta de chat con un agente: sin proyecto contesta directo y con proyecto puede leer el codigo
export const chatAgent = async ({agent, route, history, project, peers = [], rounds = 100, shortReports = true, run, onStep, runWorker}) => {
  const clean = cleanAgent(agent);
  const handoff = peers.length
    ? ` The other agents are ${peers.join(', ')}. To give one of them work, write a line that starts with @Name: and the message, for example "@${peers[0]}: check the login code and tell me what breaks". Only those lines reach them, so never say you sent, asked or dispatched something without writing that line. Their answer comes back to you as a message that starts with "Report from <name>:". Messages that start with "From <name>:" were sent to you by that agent.`
    : '';
  const where = project ? await getProjectPath(project).catch(() => '') : '';
  const place = project ? ` The team works on the project "${project}"${where ? ` in ${where}` : ''}.` : '';
  const persona = `You are ${clean.name}${clean.focus ? ` (${clean.focus})` : ''}, one agent of a team that works with the user.${place}${handoff} Answer as ${clean.name}: concrete, short when the question is short, in the language of the user.`;
  const past = (Array.isArray(history) ? history : [])
    .filter(item => item && String(item.content || '').trim())
    .slice(-30)
    .map(item => ({role: item.role === 'assistant' ? 'assistant' : 'user', content: String(item.content).slice(0, 16000)}));

  if(!past.length || past[past.length - 1].role !== 'user'){
    throw new Error('Write a message for the agent first');
  }

  // cada panel sigue su propia conversacion con claude code o antigravity y en cada turno solo manda lo nuevo
  run = run ? {...run, sessionKey: `${clean.id}|${project || ''}|${route.id}|${route.model || ''}`} : run;

  // con reportes cortos la respuesta a otro agente vuelve corta: queda en su conversacion y la relee en cada turno
  // va en el mensaje y no en el sistema para que cambiar la opcion no corte la conversacion del panel
  const asker = String(past[past.length - 1].content).match(/^From ([^:\n]{1,40}):/);
  if(shortReports && asker && peers.includes(asker[1])){
    past[past.length - 1] = {...past[past.length - 1], content: `${past[past.length - 1].content}\n\n(Your answer goes back to ${asker[1]} as a report that stays in their conversation, so keep it short, about 150 words at most: what you did or found with file and line, the files you changed, whether it runs and what is left. No code blocks or file contents, ${asker[1]} can read the files.)`};
  }

  if(clean.tools && project && runWorker){
    const last = past.pop();
    const writer = clean.edits
      ? ' You are the one who changes the code: apply fixes yourself in the project files. Use replace_in_file with the exact text to change for edits, write_file only for new files, and run the code with sandbox_run or run_command to check it works. Never ask another agent to apply a change you can make, and say which files and lines you changed.'
      : ' You can only read the project. When something must change, describe the exact change and hand it to the agent that edits code. To review changes start with git_diff and read a whole file only when the diff does not show enough.';
    const result = await runWorker({name: clean.name, role: clean.focus || clean.name, task: last.content, project, route, run, onStep, history: past, persona: persona + writer, rounds, canEdit: clean.edits});
    return {content: dropThinking(result.answer), tools: (result.tools || []).map(item => item.tool), thinking: ''};
  }

  const reply = await askRoute(route, [{role: 'system', content: persona}, ...past], null, run);
  const thinking = String(reply.reasoning || (String(reply.content || '').match(/<think>([\s\S]*?)(<\/think>|$)/i) || [])[1] || '').trim();
  return {content: dropThinking(reply.content), tools: [], thinking: thinking.slice(-4000)};
};
