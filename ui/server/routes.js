import express from 'express';
import fs from 'fs/promises';
import path from 'path';
import { exec, execFile, spawn } from 'child_process';
import { promisify } from 'util';
import { runnerUrl, paths } from './config.js';
import { getAllModels, getCurrentModel, readEngine } from './model.js';
import { contextGetProject, contextIndexProject, contextPickFiles } from './context.js';
import { getProjectPath, safeJoin } from './projects.js';
import { memoryAdd, memoryList, memorySearch } from './memory.js';
import { planCreate, planList, planUpdate } from './planner.js';
import { sandboxRead, sandboxStart, sandboxStop } from './sandbox.js';
import { cleanText, makeId, pathExists, pushUndo, readChats, readPendingData, readProjectsData, readSettings, readUndoData, saveProjectsData, saveSettings, saveUndoData, updateChats, updatePending } from './storage.js';
import { terminalList, terminalRead, terminalStart, terminalStop } from './terminal.js';
import { getAgentAnswer, runSubAgent, toolParallelAgents } from './agents.js';
import { askRoute, chatAgent, maskRoutes, readAgents, readRoutes, routeLabel, routePresets, runTeam, saveAgents, saveRoutes } from './teams.js';
import { claudeModels } from './claude.js';
import { claudeCodeModels, dropChatSession } from './claudecode.js';
import { antigravityModels } from './antigravity.js';
import { answerApproval, approveRun, queueFor, runStore, stopChildren } from './runs.js';
import { pickFiles, pickFolder } from './picker.js';
import { accessModes, normalizeMode } from './gate.js';
import { toolCreateFolder, toolDeletePath, toolGrepFiles, toolListFiles, toolListProjects, toolProposePatch, toolReadFile, toolRenamePath, toolSandboxRun, toolWriteFile } from './tools.js';

const execAsync = promisify(exec);
const execFileAsync = promisify(execFile);
const router = express.Router();

router.get('/health', async (req, res) => {
  try {
    const engine = await readEngine();
    const currentModel = engine.model || await getCurrentModel();
    const modelos = engine.model ? [] : await getAllModels();

    return res.status(200).json({
      message: 'Server OK',
      model: currentModel,
      runner: true,
      ready: !!engine.model || modelos.some(item => item.name === currentModel),
      projectsRoot: paths.projectsRoot
    });
  } catch(err) {
    return res.status(200).json({
      message: 'Server OK, but the model runner is not ready',
      model: await getCurrentModel(),
      runner: false,
      ready: false,
      projectsRoot: paths.projectsRoot
    });
  }
});

router.get('/models', async (req, res) => {
  try {
    const models = await getAllModels();
    return res.status(200).json({
      currentModel: await getCurrentModel(),
      models: models.map(item => ({
        name: item.name,
        size: item.size,
        modified_at: item.modified_at
      }))
    });
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/models/load', async (req, res) => {
  try {
    const { path: modelPath, name } = req.body || {};
    const settings = await readSettings().catch(() => ({}));
    const baseUrl = (settings.providerBaseUrl || 'http://localhost:8000/v1').replace(/\/v1\/?$/, '');

    const engineReq = await fetch(`${baseUrl}/api/models/load`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: modelPath, name })
    });

    const data = await engineReq.json();
    if(data.cargado && data.ruta){
      const current = await readSettings().catch(() => ({}));
      await saveSettings({ ...current, model: name || data.ruta });
    }
    return res.status(200).json(data);
  } catch(err) {
    return res.status(500).json({ message: err.message });
  }
});

router.post('/models/unload', async (req, res) => {
  try {
    const settings = await readSettings().catch(() => ({}));
    const baseUrl = (settings.providerBaseUrl || 'http://localhost:8000/v1').replace(/\/v1\/?$/, '');
    const reply = await fetch(`${baseUrl}/api/models/unload`, {method: 'POST'});
    return res.status(reply.status).json(await reply.json());
  } catch(err) {
    return res.status(500).json({ message: err.message });
  }
});

router.post('/models/scan', async (req, res) => {
  try {
    const { dir } = req.body || {};
    const settings = await readSettings().catch(() => ({}));
    const baseUrl = (settings.providerBaseUrl || 'http://localhost:8000/v1').replace(/\/v1\/?$/, '');

    const engineReq = await fetch(`${baseUrl}/api/models/scan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dir })
    });

    const data = await engineReq.json();
    return res.status(200).json(data);
  } catch(err) {
    return res.status(500).json({ message: err.message });
  }
});

router.get('/engine/status', async (req, res) => {
  try {
    const settings = await readSettings().catch(() => ({}));
    const baseUrl = (settings.providerBaseUrl || 'http://localhost:8000/v1').replace(/\/v1\/?$/, '');

    const engineReq = await fetch(`${baseUrl}/api/status`);
    const data = await engineReq.json();
    return res.status(200).json(data);
  } catch(err) {
    return res.status(500).json({ message: err.message });
  }
});

router.post('/engine/limits', async (req, res) => {
  try {
    const { vramReserveGb, ramReserveGb, ssdMaxGb } = req.body || {};
    const settings = await readSettings().catch(() => ({}));
    const baseUrl = (settings.providerBaseUrl || 'http://localhost:8000/v1').replace(/\/v1\/?$/, '');

    const reqLimits = await fetch(`${baseUrl}/api/limits`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ vramReserveGb, ramReserveGb, ssdMaxGb })
    });

    const data = await reqLimits.json();
    await saveSettings({ ...settings, vramReserveGb, ramReserveGb, ssdMaxGb });
    return res.status(200).json(data);
  } catch(err) {
    return res.status(500).json({ message: err.message });
  }
});

router.post('/engine/restart', async (req, res) => {
  try {
    const { vramReserveGb = 2, ramReserveGb = 8, ssdMaxGb = 64 } = req.body || {};
    const settings = await readSettings().catch(() => ({}));
    await saveSettings({ ...settings, vramReserveGb, ramReserveGb, ssdMaxGb });

    const motorRoot = path.resolve(paths.appRoot, '..');
    const masterExe = path.join(motorRoot, 'master.exe');

    if(!await pathExists(masterExe)){
      return res.status(404).json({ message: 'master.exe not found, build the engine first.' });
    }

    await new Promise(r => {
      execFile('powershell', ['-NoProfile', '-Command', `Get-Process master -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq '${masterExe}' } | Stop-Process -Force`], () => setTimeout(r, 1000));
    });

    const child = spawn(masterExe, ['8000', '127.0.0.1', '9090', 'modelos'], {
      cwd: motorRoot,
      detached: true,
      stdio: 'ignore'
    });
    child.unref();

    return res.status(200).json({ success: true, message: `Engine restarted. RAM kept free ${ramReserveGb} GB, VRAM kept free ${vramReserveGb} GB.` });
  } catch(e) {
    return res.status(500).json({ message: e.message });
  }
});

router.get('/settings', async (req, res) => {
  try {
    return res.status(200).json({settings: await readSettings()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

const updateEnvVar = async (key, value) => {
  const envPath = path.join(paths.appRoot, '.env');

  try {
    let text = '';

    try {
      text = await fs.readFile(envPath, 'utf8');
    } catch(e) {
      text = '';
    }

    const line = `${key}=${value}`;

    if(new RegExp(`^${key}=.*$`, 'm').test(text)){
      text = text.replace(new RegExp(`^${key}=.*$`, 'm'), line);
    } else {
      text = text.trimEnd() + `\n${line}\n`;
    }

    await fs.writeFile(envPath, text);
  } catch(e) {
  }
};

router.post('/style/pick', async (req, res) => {
  try {
    const picked = await pickFiles({title: 'Pick files with your code'});
    const current = await readSettings();
    const styleFiles = [...new Set([...(current.styleFiles || []), ...picked])].slice(0, 12);
    await saveSettings({...current, styleFiles});
    return res.status(200).json({styleFiles});
  } catch(e) {
    return res.status(500).json({message: e.message});
  }
});

router.post('/planner', async (req, res) => {
  const current = await readSettings();
  const plannerRoute = cleanText(req.body?.route);
  await saveSettings({...current, plannerRoute});
  return res.status(200).json({plannerRoute});
});

router.post('/style/remove', async (req, res) => {
  const current = await readSettings();
  const styleFiles = (current.styleFiles || []).filter(item => item !== req.body?.path);
  await saveSettings({...current, styleFiles});
  return res.status(200).json({styleFiles});
});

router.put('/settings', async (req, res) => {
  const {model, fileProtection, accessMode, allowNetwork, language, contextMessages, maxToolLoops, reverseTool, agentEdits, globalMemory, uncensored, ghidraPort, idaPort, providerBaseUrl, providerApiKey, numCtx, temperature, thinkDepth, thinkCap, imageBaseUrl, imageModel, imageApiKey} = req.body ?? {};

  if(accessMode !== undefined && ![...accessModes, 'ask', 'full'].includes(accessMode)){
    return res.status(400).json({message: 'accessMode must be manual, plan or auto.'});
  }

  if(allowNetwork !== undefined && typeof allowNetwork !== 'boolean'){
    return res.status(400).json({message: 'allowNetwork must be true or false.'});
  }

  try {
    const current = await readSettings();
    const nextGhidraPort = Math.min(65535, Math.max(1, Number(ghidraPort || current.ghidraPort)));
    const nextIdaPort = Math.min(65535, Math.max(1, Number(idaPort || current.idaPort)));
    const nextNumCtx = numCtx === undefined
      ? current.numCtx
      : Number(numCtx) > 0
        ? Math.min(1048576, Math.max(2048, Math.round(Number(numCtx))))
        : null;
    const nextTemperature = temperature === undefined
      ? current.temperature
      : temperature !== null && temperature !== '' && Number.isFinite(Number(temperature))
        ? Math.min(2, Math.max(0, Number(temperature)))
        : null;
    const next = {
      ...current,
      model: cleanText(model) || current.model,
      fileProtection: ['normal','protected','isolated'].includes(fileProtection) ? fileProtection : current.fileProtection,
      accessMode: normalizeMode(accessMode, current.accessMode),
      allowNetwork: typeof allowNetwork === 'boolean' ? allowNetwork : current.allowNetwork === true,
      language: ['es', 'en'].includes(language) ? language : current.language,
      contextMessages: Math.min(60, Math.max(4, Number(contextMessages || current.contextMessages))),
      maxToolLoops: Math.min(500, Math.max(1, Number(maxToolLoops || current.maxToolLoops))),
      reverseTool: ['auto', 'ghidra', 'ida'].includes(reverseTool) ? reverseTool : current.reverseTool,
      agentEdits: typeof agentEdits === 'boolean' ? agentEdits : current.agentEdits !== false,
      globalMemory: typeof globalMemory === 'boolean' ? globalMemory : current.globalMemory === true,
      uncensored: typeof uncensored === 'boolean' ? uncensored : current.uncensored === true,
      ghidraPort: nextGhidraPort,
      idaPort: nextIdaPort,
      providerBaseUrl: cleanText(providerBaseUrl === undefined ? current.providerBaseUrl : providerBaseUrl) || 'http://localhost:8000/v1',
      providerApiKey: providerApiKey === undefined || providerApiKey === '***' ? (current.providerApiKey || '') : cleanText(providerApiKey),
      numCtx: nextNumCtx,
      temperature: nextTemperature,
      thinkDepth: ['off', 'light', 'normal', 'deep', 'full'].includes(thinkDepth) ? thinkDepth : current.thinkDepth,
      thinkCap: [0, 2048, 8192, 32768].includes(Number(thinkCap)) && thinkCap !== undefined ? Number(thinkCap) : current.thinkCap,
      imageBaseUrl: imageBaseUrl === undefined ? (current.imageBaseUrl || '') : cleanText(imageBaseUrl),
      imageModel: imageModel === undefined ? (current.imageModel || '') : cleanText(imageModel),
      imageApiKey: imageApiKey === undefined || imageApiKey === '***' ? (current.imageApiKey || '') : cleanText(imageApiKey),
      updatedAt: new Date().toISOString()
    };

    await saveSettings(next);
    await updateEnvVar('GHIDRA_PORT', nextGhidraPort);
    await updateEnvVar('IDA_PORT', nextIdaPort);
    const safeSettings = {...next, providerApiKey: next.providerApiKey ? '***' : '', imageApiKey: next.imageApiKey ? '***' : ''};
    return res.status(200).json({message: 'Settings guardados', settings: safeSettings});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.put('/settings/model', async (req, res) => {
  const {model} = req.body ?? {};
  const cleanModel = cleanText(model);

  if(!cleanModel){
    return res.status(400).json({message: 'Model required'});
  }

  try {
    const settings = await readSettings();
    settings.model = cleanModel;
    settings.updatedAt = new Date().toISOString();
    await saveSettings(settings);

    return res.status(200).json({message: 'Model updated', model: cleanModel});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

// los ultimos mensajes de un chat, y cuantos quedan antes sin mandar
const lastMessages = (chat, last, before) => {
  const all = Array.isArray(chat.messages) ? chat.messages : [];
  const end = before === undefined ? all.length : Math.min(all.length, Math.max(0, Number(before) || 0));
  const older = Math.max(0, end - Math.max(1, Number(last) || 30));
  // lo gastado en los que no se mandan, para que el total del chat siga completo
  const used = {sent: 0, received: 0, cached: 0};

  for(const item of all.slice(0, older)){
    if(item.role !== 'assistant' || !item.usage) continue;
    used.sent += Number(item.usage.inputTokens || 0);
    used.received += Number(item.usage.outputTokens || 0);
    used.cached += Number(item.usage.cachedTokens || 0);
  }

  return {...chat, messages: all.slice(older, end), older, olderUsage: used};
};

// los mensajes que la app no tiene cargados se quedan como estan
const olderOf = (chat, older) => (chat?.messages || []).slice(0, Math.max(0, Number(older) || 0));

router.get('/chats', async (req, res) => {
  try {
    const data = await readChats();

    // con last va la lista sin mensajes, menos el primer chat que es el que se abre
    if(req.query.last){
      data.chats = data.chats.map((chat, index) => index ? {...chat, messages: undefined, memo: undefined} : lastMessages(chat, req.query.last));
    }

    return res.status(200).json(data);
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/chats/:id', async (req, res) => {
  try {
    const chat = (await readChats()).chats.find(item => item.id === req.params.id);

    if(!chat){
      return res.status(404).json({message: 'Chat no existe'});
    }

    return res.status(200).json({chat: lastMessages(chat, req.query.last, req.query.before)});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/chats', async (req, res) => {
  const {title} = req.body ?? {};

  try {
    // el saludo queda guardado en el chat: se escribe en el idioma de la app
    const settings = await readSettings();
    const hello = settings.language === 'es' ? 'Chat nuevo. Elige un proyecto o dime qué revisar.' : 'New chat. Choose a project or tell me what to review.';
    const chat = {
      id: makeId(),
      title: cleanText(title) || 'New chat',
      project: '',
      messages: [{role: 'assistant', content: hello}],
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString()
    };

    await updateChats(data => {
      data.chats.unshift(chat);
    });

    return res.status(200).json({chat});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.put('/chats/:id', async (req, res) => {
  const {title, project, messages, older, thinkDepth, thinkCap, accessMode} = req.body ?? {};

  try {
    const chat = await updateChats(data => {
      const found = data.chats.find(item => item.id === req.params.id);

      if(!found){
        return null;
      }

      if(title !== undefined) found.title = cleanText(title) || found.title;
      if(project !== undefined) found.project = cleanText(project);
      if(Array.isArray(messages)) found.messages = [...olderOf(found, older), ...messages];
      if(['off', 'light', 'normal', 'deep', 'full'].includes(thinkDepth)) found.thinkDepth = thinkDepth;
      if(thinkCap !== undefined && [0, 2048, 8192, 32768].includes(Number(thinkCap))) found.thinkCap = Number(thinkCap);
      if([...accessModes, 'ask', 'full'].includes(accessMode)) found.accessMode = normalizeMode(accessMode);

      found.updatedAt = new Date().toISOString();
      return found;
    });

    if(!chat){
      return res.status(404).json({message: 'Chat no existe'});
    }

    return res.status(200).json({chat: {...chat, messages: undefined}});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

// borra una pregunta y todo lo que se contesto hasta la siguiente
router.delete('/chats/:id/messages/:at', async (req, res) => {
  const at = Number(req.params.at);

  try {
    if(liveRuns.has(req.params.id)){
      return res.status(409).json({message: 'This chat is already working. Stop it or wait for it to finish.'});
    }

    const count = await updateChats(data => {
      const found = data.chats.find(item => item.id === req.params.id);
      const asked = found?.messages?.[at];

      // si el chat cambio desde otro aparato el numero ya no es el de esa pregunta
      if(asked?.role !== 'user' || asked.steer || cleanText(asked.content) !== cleanText(req.body?.content)){
        return 0;
      }

      const next = found.messages.findIndex((item, index) => index > at && item.role === 'user' && !item.steer);
      const total = (next < 0 ? found.messages.length : next) - at;
      found.messages.splice(at, total);
      // el titulo sale de la primera pregunta y el resumen puede contar lo borrado
      if(found.title === cleanText(asked.content).slice(0, 40)) found.title = 'New chat';
      delete found.memo;
      found.updatedAt = new Date().toISOString();
      return total;
    });

    if(!count){
      return res.status(409).json({message: 'This chat changed. Open it again and try once more.'});
    }

    dropChatSession(req.params.id);
    return res.status(200).json({count});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.delete('/chats/:id', async (req, res) => {
  try {
    await updateChats(data => {
      data.chats = data.chats.filter(item => item.id !== req.params.id);
    });
    dropChatSession(req.params.id);

    return res.status(200).json({message: 'Chat eliminado'});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/projects', async (req, res) => {
  try {
    return res.status(200).json({projects: await toolListProjects(), root: paths.projectsRoot});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/projects', async (req, res) => {
  const {name, projectPath} = req.body ?? {};
  const cleanName = cleanText(name);
  const cleanPath = cleanText(projectPath);

  if(!cleanName && !cleanPath){
    return res.status(400).json({message: 'Nombre o ruta requerido'});
  }

  try {
    if(cleanPath){
      const finalPath = path.resolve(cleanPath);
      await fs.mkdir(finalPath, {recursive: true});

      const data = await readProjectsData();
      const finalName = cleanName || path.basename(finalPath);

      if(!data.projects.some(item => item.name === finalName)){
        data.projects.push({name: finalName, path: finalPath});
      }

      await saveProjectsData(data);
    } else {
      await fs.mkdir(safeJoin(paths.projectsRoot, cleanName), {recursive: true});
    }

    return res.status(200).json({projects: await toolListProjects()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/projects/pick', async (req, res) => {
  try {
    const selectedPath = await pickFolder({title: 'Open a project folder', start: cleanText(req.body?.start), button: 'Open project'});

    if(!selectedPath){
      return res.status(200).json({cancelled: true});
    }

    const data = await readProjectsData();
    const same = data.projects.find(item => path.resolve(item.path || '').toLowerCase() === path.resolve(selectedPath).toLowerCase());

    if(same){
      return res.status(200).json({project: {name: same.name, path: same.path}, projects: await toolListProjects()});
    }

    const base = path.basename(selectedPath) || selectedPath;
    let name = base;
    for(let n = 2; data.projects.some(item => item.name === name); n++){
      name = `${base} ${n}`;
    }
    data.projects.push({name, path: selectedPath});
    await saveProjectsData(data);

    return res.status(200).json({project: {name, path: selectedPath}, projects: await toolListProjects()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/projects/:project/files', async (req, res) => {
  try {
    const out = await toolListFiles({project: req.params.project, maxItems: 2500});
    return res.status(200).json(Array.isArray(out) ? {files: out} : out);
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/projects/:project/file', async (req, res) => {
  try {
    return res.status(200).json({content: await toolReadFile({project: req.params.project, file: req.query.path})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

// svg no: es texto y puede traer codigo dentro
router.get('/projects/:project/image', async (req, res) => {
  try {
    const file = safeJoin(await getProjectPath(req.params.project), cleanText(req.query.path));

    if(!/\.(png|jpe?g|gif|webp|bmp|avif|ico)$/i.test(file)){
      return res.status(415).json({message: 'Not an image'});
    }

    res.setHeader('X-Content-Type-Options', 'nosniff');
    return res.sendFile(file, {dotfiles: 'allow', cacheControl: false}, err => err && !res.headersSent && res.status(404).json({message: 'Image not found'}));
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/projects/:project/search', async (req, res) => {
  try {
    return res.status(200).json({matches: await toolGrepFiles({project: req.params.project, query: req.query.q, pattern: req.query.pattern})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/projects/:project/changes', async (req, res) => {
  try {
    const plain = (value) => cleanText(value).replace(/\\/g, '/').replace(/^\.\//, '');
    const target = plain(req.query.path);
    const owner = cleanText(req.params.project);
    const data = await readUndoData();
    const mine = data.items.filter(item => item.project === owner && plain(item.target) === target && (item.action === 'restore' || item.action === 'delete-created'));

    if(!mine.length){
      return res.status(200).json({before: null});
    }

    let first = mine[0];
    let edits = 1;
    for(const item of mine.slice(1)){
      if(new Date(first.createdAt) - new Date(item.createdAt) > 15 * 60 * 1000) break;
      first = item;
      edits++;
    }

    const before = first.action === 'delete-created'
      ? ''
      : await fs.readFile(first.backupPath, 'utf8').catch(() => null);
    return res.status(200).json({before, since: first.createdAt, edits});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.put('/projects/:project/file', async (req, res) => {
  const {file, content} = req.body ?? {};

  try {
    return res.status(200).json({message: await toolWriteFile({project: req.params.project, file, content})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.delete('/projects/:project/path', async (req, res) => {
  try {
    return res.status(200).json({message: await toolDeletePath({project: req.params.project, target: req.query.path})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/projects/:project/folder', async (req, res) => {
  try {
    return res.status(200).json({message: await toolCreateFolder({project: req.params.project, folder: req.body?.folder})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.put('/projects/:project/rename', async (req, res) => {
  const {from, to} = req.body ?? {};

  try {
    return res.status(200).json({message: await toolRenamePath({project: req.params.project, from, to})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/undo', async (req, res) => {
  try {
    const data = await readUndoData();
    const item = data.items.shift();

    if(!item){
      return res.status(400).json({message: 'Nada para deshacer'});
    }

    const projectPath = await getProjectPath(item.project);

    if(item.action === 'restore'){
      const targetPath = safeJoin(projectPath, item.target);
      await fs.rm(targetPath, {recursive: true, force: true});
      await fs.mkdir(path.dirname(targetPath), {recursive: true});
      await fs.cp(item.backupPath, targetPath, {recursive: true});
    }

    if(item.action === 'delete-created'){
      await fs.rm(safeJoin(projectPath, item.target), {recursive: true, force: true});
    }

    if(item.action === 'rename'){
      const fromPath = safeJoin(projectPath, item.from);
      const toPath = safeJoin(projectPath, item.to);
      await fs.mkdir(path.dirname(toPath), {recursive: true});
      await fs.rename(fromPath, toPath);
    }

    await saveUndoData(data);
    return res.status(200).json({message: 'Deshecho', item});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/pending', async (req, res) => {
  try {
    const data = await readPendingData();
    return res.status(200).json({
      items: data.items.filter(item => item.status === 'pending').map(item => ({
        id: item.id,
        type: item.type,
        title: item.title,
        project: item.project,
        tool: item.tool || '',
        command: item.command || '',
        cwd: item.cwd || '',
        details: item.details || '',
        chatId: item.chatId || '',
        createdAt: item.createdAt,
        files: (item.files || []).map(file => ({
          file: file.file,
          conflict: file.conflict,
          reason: file.reason,
          diff: file.diff
        }))
      }))
    });
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/pending/:id/deny', async (req, res) => {
  try {
    const data = await readPendingData();
    const item = data.items.find(curr => curr.id === req.params.id);

    if(!item){
      return res.status(404).json({message: 'This request does not exist anymore.'});
    }

    await updatePending(item.id, {status: 'denied'});
    answerApproval(item.id, 'denied');

    return res.status(200).json({message: 'Denied'});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/pending/:id/approve', async (req, res) => {
  try {
    const data = await readPendingData();
    const item = data.items.find(curr => curr.id === req.params.id);

    if(!item){
      return res.status(404).json({message: 'This request does not exist anymore.'});
    }

    if(item.status !== 'pending'){
      return res.status(400).json({message: 'This request was already answered.'});
    }

    if(answerApproval(item.id, 'approved')){
      await updatePending(item.id, {status: 'approved'});
      return res.status(200).json({message: 'Approved'});
    }

    if(item.type !== 'patch'){
      await updatePending(item.id, {status: 'expired'});
      return res.status(410).json({message: 'This request belonged to a run that has already ended, so nothing was run. Ask the agent again.'});
    }

    if((item.files || []).some(file => file.conflict)){
      return res.status(409).json({message: 'This patch has a conflict and cannot be applied.'});
    }

    const projectPath = await getProjectPath(item.project);

    for(const file of item.files || []){
      const filePath = safeJoin(projectPath, file.file);
      const existed = await pathExists(filePath);
      const backupPath = path.join(paths.backupsDir, makeId());

      if(existed){
        await fs.cp(filePath, backupPath, {recursive: true});
      }

      await fs.mkdir(path.dirname(filePath), {recursive: true});
      await fs.writeFile(filePath, file.newContent);

      await pushUndo({
        action: existed ? 'restore' : 'delete-created',
        project: item.project,
        target: file.file,
        backupPath: existed ? backupPath : null
      });
    }

    await updatePending(item.id, {status: 'approved'});

    return res.status(200).json({message: 'Approved'});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/sandbox/run', async (req, res) => {
  const {project, command} = req.body ?? {};

  try {
    return res.status(200).json({message: 'Sandbox OK', result: await toolSandboxRun({project, command})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/sandbox/start', async (req, res) => {
  try {
    return res.status(200).json({session: await sandboxStart(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/sandbox/:id', async (req, res) => {
  try {
    return res.status(200).json({session: await sandboxRead({id: req.params.id})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/sandbox/:id/stop', async (req, res) => {
  try {
    return res.status(200).json({session: await sandboxStop({id: req.params.id})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/terminal/start', async (req, res) => {
  try {
    return res.status(200).json({session: await terminalStart(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/terminal', async (req, res) => {
  try {
    return res.status(200).json({sessions: await terminalList()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/terminal/:id', async (req, res) => {
  try {
    return res.status(200).json({session: await terminalRead({id: req.params.id})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/terminal/:id/stop', async (req, res) => {
  try {
    return res.status(200).json({session: await terminalStop({id: req.params.id})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/context/index', async (req, res) => {
  try {
    return res.status(200).json({context: await contextIndexProject(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/context/:project', async (req, res) => {
  try {
    return res.status(200).json({context: await contextGetProject({project: req.params.project})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/context/pick', async (req, res) => {
  try {
    return res.status(200).json({files: await contextPickFiles(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/memory', async (req, res) => {
  try {
    return res.status(200).json({item: await memoryAdd(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/memory', async (req, res) => {
  try {
    return res.status(200).json({items: await memorySearch({query: req.query.q})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/memory/all', async (req, res) => {
  try {
    return res.status(200).json({items: await memoryList()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/plans', async (req, res) => {
  try {
    return res.status(200).json({plan: await planCreate(req.body ?? {})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.get('/plans', async (req, res) => {
  try {
    return res.status(200).json({plans: await planList()});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.put('/plans/:planId/steps/:stepId', async (req, res) => {
  try {
    return res.status(200).json({plan: await planUpdate({
      planId: req.params.planId,
      stepId: req.params.stepId,
      ...req.body
    })});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/agents/parallel', async (req, res) => {
  const {project, task, agents} = req.body ?? {};

  try {
    return res.status(200).json({message: 'Subagents OK', results: await toolParallelAgents({project, task, agents})});
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

router.post('/patch/preview', async (req, res) => {
  const {project, changes, title} = req.body ?? {};

  try {
    return res.status(200).json({
      message: 'Patch pending',
      patch: await toolProposePatch({project, changes, title})
    });
  } catch(err) {
    return res.status(500).json({message: err.message});
  }
});

const liveRuns = new Map();
const queueLimit = Number(process.env.SNEO_QUEUE_LIMIT) || 8;

const openControl = () => {
  let finish = null;
  const control = {cancelled: false, steer: [], abort: new AbortController(), run: null};
  control.finished = new Promise(resolve => {
    finish = resolve;
  });
  control.finish = finish;
  return control;
};

const cancelControl = (control) => {
  if(!control || control.cancelled){
    return;
  }

  control.cancelled = true;
  control.abort.abort();
};

const runChat = async ({body, control, onEvent}) => {
  const {message, history, older, chatId, project, image, reverseTool, thinkDepth, thinkCap, accessMode} = body;
  const cleanMessage = cleanText(message);
  const cleanHistory = Array.isArray(history) ? history : [];
  const settings = await readSettings();
  const chats = chatId ? await readChats() : {chats: []};
  const chat = chats.chats.find(item => item.id === chatId) || null;
  const run = {
    id: makeId(),
    chatId: chatId || '',
    mode: normalizeMode(accessMode || chat?.accessMode, settings.accessMode),
    signal: control.abort.signal,
    onEvent,
    children: new Set(),
    subagents: new Map()
  };

  control.run = run;
  control.abort.signal.addEventListener('abort', () => stopChildren(run), {once: true});

  const agent = await runStore.run(run, () => getAgentAnswer({
    message: cleanMessage,
    history: [...olderOf(chat, older).filter(item => !item.partial).map(item => ({role: item.role, content: item.content})), ...cleanHistory],
    project: cleanText(project),
    reverseTool: cleanText(reverseTool),
    onEvent,
    control,
    thinkDepth: ['off', 'light', 'normal', 'deep', 'full'].includes(thinkDepth) ? thinkDepth : null,
    thinkCap: [0, 2048, 8192, 32768].includes(Number(thinkCap)) ? Number(thinkCap) : 0,
    image: typeof image === 'string' && image ? image.replace(/^data:image\/[a-z]+;base64,/, '') : null,
    ratio: chat?.ratio,
    memo: chat?.memo
  })).finally(() => {
    // desde aqui ya nadie lee mensajes nuevos de esta respuesta
    control.closed = true;
  });

  const nextMessages = [
    ...cleanHistory,
    {role: 'user', content: cleanMessage},
    {role: 'assistant', content: agent.answer, tools: agent.tools, thoughts: agent.thoughts, steps: agent.steps, usage: agent.usage, mode: agent.mode}
  ];

  if(chatId){
    await updateChats(data => {
      const found = data.chats.find(item => item.id === chatId);

      if(!found){
        return null;
      }

      found.messages = [...olderOf(found, older), ...nextMessages];
      found.project = cleanText(project);
      found.title = found.title === 'New chat' || found.title === 'Nuevo chat' ? cleanMessage.slice(0, 40) : found.title;
      found.ratio = agent.ratio;
      found.memo = agent.memo;
      found.updatedAt = new Date().toISOString();
      return found;
    });
  }

  return agent;
};

router.post('/chat/stop', async (req, res) => {
  const control = liveRuns.get(cleanText(req.body?.chatId));

  if(!control){
    return res.status(200).json({active: false});
  }

  cancelControl(control);
  await Promise.race([control.finished, new Promise(resolve => setTimeout(resolve, 8000))]);
  return res.status(200).json({active: true, stopped: true});
});

// lo que va haciendo una respuesta, para que la pc y el celular vean el mismo chat
const noteLive = (live, event) => {
  if(event.type === 'thought' && event.thought){
    live.thoughts = event.delta && live.fresh ? `${live.thoughts}${event.thought}` : live.thoughts ? `${live.thoughts}\n\n${event.thought}` : event.thought;
    live.fresh = Boolean(event.delta);
  }

  if(event.type === 'step' && event.step){
    const at = live.steps.findIndex(item => item.tool === event.step.tool && item.file === event.step.file && item.status === 'running');

    if(at >= 0 && event.step.status !== 'running'){
      live.steps[at] = event.step;
    } else {
      live.steps = [...live.steps, event.step].slice(-30);
    }
  }

  if(event.type === 'speed'){
    live.speed = Number(event.speed) || 0;
  }
};

router.get('/chat/live', (req, res) => {
  const live = liveRuns.get(cleanText(req.query?.chatId))?.live;
  return res.status(200).json(live ? {active: true, ...live} : {active: false});
});

router.post('/chat/steer', async (req, res) => {
  const control = liveRuns.get(cleanText(req.body?.chatId));
  const text = cleanText(req.body?.message);
  const image = typeof req.body?.image === 'string' && req.body.image ? req.body.image.replace(/^data:image\/[a-z]+;base64,/, '') : '';

  if(!control || control.closed || control.cancelled){
    return res.status(200).json({active: false});
  }

  if(text || image){
    control.steer.push({text, image});
    control.live?.steers.push(text);
    // el agente principal espera a los otros: se paran para que lea el mensaje ahora
    for(const sub of control.run?.subagents?.values() || []){
      sub.abort.abort();
    }
  }

  return res.status(200).json({active: true, queued: true});
});

router.post('/chat/subagent/stop', async (req, res) => {
  const sub = liveRuns.get(cleanText(req.body?.chatId))?.run?.subagents?.get(cleanText(req.body?.subagentId));

  if(!sub){
    return res.status(200).json({active: false});
  }

  sub.abort.abort();
  return res.status(200).json({active: true, stopped: true});
});

router.post('/chat/subagent/steer', async (req, res) => {
  const sub = liveRuns.get(cleanText(req.body?.chatId))?.run?.subagents?.get(cleanText(req.body?.subagentId));
  const text = cleanText(req.body?.message);

  if(!sub){
    return res.status(200).json({active: false});
  }

  if(text){
    sub.steer.push(text);
    sub.noted?.();
  }

  return res.status(200).json({active: true, queued: true});
});

router.post('/chat/mode', async (req, res) => {
  const control = liveRuns.get(cleanText(req.body?.chatId));

  if(!control?.run){
    return res.status(200).json({active: false});
  }

  const mode = normalizeMode(req.body?.mode, control.run.mode);
  control.run.mode = mode;
  const released = mode === 'auto' && control.run.protection === 'normal' ? await approveRun(control.run.id) : 0;

  return res.status(200).json({active: true, mode, released});
});

router.get('/team/routes', async (req, res) => {
  return res.status(200).json({routes: maskRoutes(await readRoutes()), presets: routePresets, claudeModels, claudeCodeModels});
});

router.put('/team/routes', async (req, res) => {
  try {
    return res.status(200).json({routes: maskRoutes(await saveRoutes(req.body?.routes))});
  } catch(e) {
    return res.status(400).json({message: String(e.message || e)});
  }
});

router.post('/team/routes/test', async (req, res) => {
  const route = (await readRoutes()).find(item => item.id === cleanText(req.body?.id));

  if(!route){
    return res.status(404).json({message: 'That route is not saved yet.'});
  }

  const startedAt = Date.now();

  try {
    const reply = await askRoute(route, [{role: 'user', content: 'Answer with the single word OK.'}], null, {signal: AbortSignal.timeout(90000)});
    let model = '';
    if(route.kind === 'local'){
      const state = await fetch(`${route.baseUrl.replace(/\/v1$/, '')}/api/models`, {signal: AbortSignal.timeout(3000)}).then(answer => answer.json()).catch(() => ({}));
      model = String(state.currentModel || '').split(/[\\/]/).pop();
    }
    return res.status(200).json({ok: true, answer: String(reply.content || '').trim().slice(0, 200), ms: Date.now() - startedAt, model});
  } catch(e) {
    return res.status(200).json({ok: false, message: String(e.message || e)});
  }
});

router.post('/team/models', async (req, res) => {
  const route = (await readRoutes()).find(item => item.id === cleanText(req.body?.id));

  if(!route){
    return res.status(404).json({message: 'That route is not saved yet.'});
  }

  if(route.kind === 'claude'){
    return res.status(200).json({models: claudeModels.map(item => item.id)});
  }

  if(route.kind === 'claudecode'){
    return res.status(200).json({models: claudeCodeModels.map(item => item.id).filter(Boolean)});
  }

  if(route.kind === 'agy'){
    const models = (await antigravityModels()).map(item => item.id);
    return res.status(200).json({models, message: models.length ? '' : 'Antigravity is not installed or not signed in on this PC'});
  }

  try {
    // una direccion mal puesta contesta 404 sin cuerpo y salia unexpected end of json input en vez del codigo
    const answer = await fetch(`${route.baseUrl}/models`, {headers: route.apiKey ? {Authorization: `Bearer ${route.apiKey}`} : {}, signal: AbortSignal.timeout(20000)});
    if(!answer.ok){
      return res.status(200).json({models: [], message: `Provider answered ${answer.status}, check the address`});
    }
    const list = await answer.json();
    // google pone models/ adelante y mezcla modelos de voz imagen y live que no sirven para chatear
    const notChat = /(tts|image|imagen|embedding|veo|lyria|genie|live|transcribe|audio|aqa|robotics|computer-use|nano-banana|whisper|dall-e|moderation|realtime|deep-research)/i;
    const models = [...new Set((list.data || list.models || []).map(item => String(item.id || item.name || '').replace(/^models\//, '')).filter(name => name && !notChat.test(name)))]
      .sort((a, b) => b.localeCompare(a, 'en', {numeric: true}))
      .slice(0, 300);
    return res.status(200).json({models});
  } catch(e) {
    return res.status(200).json({models: [], message: String(e.message || e)});
  }
});

router.post('/team/run', async (req, res) => {
  const all = await readRoutes();
  const used = [req.body?.planner, req.body?.lead, ...(Array.isArray(req.body?.workers) ? req.body.workers : [])]
    .map(id => all.find(item => item.id === cleanText(id)))
    .filter(Boolean);

  for(const route of used){
    if(!await routeLoaded(route)){
      return res.status(409).json({message: `${route.name} has no model loaded yet. Load it in Agents, Models.`});
    }
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const stop = new AbortController();
  const send = (data) => {
    if(!res.writableEnded && !res.destroyed){
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    }
  };
  const heartbeat = setInterval(() => send({type: 'ping'}), 15000);
  res.on('close', () => {
    if(!res.writableEnded){
      stop.abort();
    }
  });

  try {
    const body = req.body ?? {};
    const result = await runTeam({
      task: body.task,
      project: body.project,
      mode: body.mode,
      planner: body.planner,
      workers: body.workers,
      lead: body.lead,
      maxAgents: body.maxAgents,
      onEvent: send,
      signal: stop.signal,
      runWorker: runSubAgent
    });
    send({type: 'team-done', result});
  } catch(e) {
    send({type: 'team-error', message: stop.signal.aborted ? 'Stopped.' : String(e.message || e)});
  } finally {
    clearInterval(heartbeat);
    res.end();
  }
});

// un motor de esta pc solo contesta a los agentes cuando su modelo esta cargado
const routeLoaded = async (route) => {
  if(route.kind !== 'local' || !/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(route.baseUrl || '')){
    return true;
  }

  const base = route.baseUrl.replace(/\/v1\/?$/, '');

  try {
    const pool = await fetch(`${base}/api/pool`, {signal: AbortSignal.timeout(3000)}).then(answer => answer.json());
    return pool.generation === 'ready';
  } catch(e) {
    return false;
  }
};

router.get('/team/agents', async (req, res) => {
  return res.status(200).json({agents: await readAgents()});
});

router.put('/team/agents', async (req, res) => {
  try {
    return res.status(200).json({agents: await saveAgents(req.body?.agents)});
  } catch(e) {
    return res.status(400).json({message: String(e.message || e)});
  }
});

// un mensaje a un agente de la vista de conversaciones: contesta por su ruta y avisa cada herramienta que usa
router.post('/team/chat', async (req, res) => {
  const body = req.body ?? {};
  const route = (await readRoutes()).find(item => item.id === cleanText(body.agent?.route));

  if(!route){
    return res.status(400).json({message: 'Pick the model this agent answers with first.'});
  }

  if(!await routeLoaded(route)){
    return res.status(409).json({message: 'The model of this agent is not loaded yet. Load it in Agents, Models.'});
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const stop = new AbortController();
  const send = (data) => {
    if(!res.writableEnded && !res.destroyed){
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    }
  };
  const heartbeat = setInterval(() => send({type: 'ping'}), 15000);
  const startedAt = Date.now();
  res.on('close', () => {
    if(!res.writableEnded){
      stop.abort();
    }
  });
  // la misma medida de velocidad que el workspace, sumada en todas las vueltas del agente
  const usage = {inputTokens: 0, outputTokens: 0, cachedTokens: 0, lastPromptTokens: 0, contextLimit: 0, thinkMs: 0, writeMs: 0, toolMs: 0, firstTokenMs: 0, outputSpeed: 0, promptSpeed: 0, rounds: 0, toolCalls: 0};

  // los agentes corren con su propio modo de permisos y las aprobaciones salen en su panel
  const agentRun = {
    id: makeId(),
    chatId: '',
    mode: normalizeMode(body.mode, (await readSettings()).accessMode),
    signal: stop.signal,
    onEvent: event => {
      if(event.type === 'approval' || event.type === 'approval-done') send(event);
    },
    children: new Set()
  };
  stop.signal.addEventListener('abort', () => stopChildren(agentRun), {once: true});

  try {
    const reply = await runStore.run(agentRun, () => chatAgent({
      agent: body.agent,
      route,
      history: body.history,
      project: cleanText(body.project),
      peers: (Array.isArray(body.peers) ? body.peers : []).map(cleanText).filter(Boolean).slice(0, 8),
      rounds: Math.min(1000, Math.max(1, Math.round(Number(body.rounds)) || 100)),
      shortReports: body.shortReports !== false,
      run: {signal: stop.signal, usage},
      onStep: step => send({type: 'step', tool: step.tool || '', detail: step.detail || '', thought: step.thought || '', usage: {...usage}}),
      runWorker: runSubAgent
    }));
    send({type: 'reply', content: reply.content, tools: reply.tools, thinking: reply.thinking || '', usage: {...usage}, ms: Date.now() - startedAt, route: routeLabel(route)});
  } catch(e) {
    send({type: 'error', message: stop.signal.aborted ? 'Stopped.' : String(e.message || e)});
  } finally {
    clearInterval(heartbeat);
    res.end();
  }
});

router.post('/chat/stream', async (req, res) => {
  const body = req.body ?? {};
  const chatId = cleanText(body.chatId);
  const key = chatId || `run-${makeId()}`;

  if(!cleanText(body.message) && !body.image){
    return res.status(400).json({message: 'Write a message first.'});
  }

  if(liveRuns.has(key)){
    return res.status(409).json({message: 'This chat is already working. Stop it or wait for it to finish.'});
  }

  const settings = await readSettings();
  const queue = queueFor(settings.providerBaseUrl || runnerUrl, queueLimit);

  if(queue.full){
    res.setHeader('Retry-After', '30');
    return res.status(429).json({message: `SNEO is busy: ${queue.limit} requests are already waiting for the model. Try again in a minute.`});
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const live = {message: cleanText(body.message), steers: [], thoughts: '', steps: [], speed: 0, fresh: false};
  const sendEvent = (data) => {
    noteLive(live, data);

    if(!res.writableEnded && !res.destroyed){
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    }
  };
  const heartbeat = setInterval(() => {
    if(!res.writableEnded && !res.destroyed){
      res.write(': ping\n\n');
    }
  }, 15000);
  const control = openControl();
  control.live = live;
  let leave = null;

  liveRuns.set(key, control);
  res.on('close', () => {
    if(!res.writableEnded){
      cancelControl(control);
    }
  });

  try {
    leave = await queue.enter(control.abort.signal, position => sendEvent({type: 'queued', position}));
    sendEvent({type: 'started'});

    const agent = await runChat({body: {...body, chatId}, control, onEvent: sendEvent});
    sendEvent({type: 'done', message: agent.answer, tools: agent.tools, thoughts: agent.thoughts, steps: agent.steps, usage: agent.usage, mode: agent.mode, stopped: !!agent.stopped, unread: control.steer.map(item => item.text).filter(Boolean)});
  } catch(err) {
    if(control.cancelled){
      sendEvent({type: 'done', message: leave ? 'Stopped by you.' : 'Stopped before it started.', tools: [], steps: [], stopped: true});
    } else {
      console.log('chat stream failed', err.message);
      sendEvent({type: 'error', message: err.message || 'The message could not be completed. Try again.'});
    }
  } finally {
    leave?.();
    clearInterval(heartbeat);

    if(liveRuns.get(key) === control){
      liveRuns.delete(key);
    }

    control.finish();

    if(!res.writableEnded){
      res.end();
    }
  }
});

router.post('/chat', async (req, res) => {
  const body = req.body ?? {};
  const chatId = cleanText(body.chatId);
  const key = chatId || `run-${makeId()}`;

  if(!cleanText(body.message)){
    return res.status(400).json({message: 'Write a message first.'});
  }

  if(liveRuns.has(key)){
    return res.status(409).json({message: 'This chat is already working. Stop it or wait for it to finish.'});
  }

  const settings = await readSettings();
  const queue = queueFor(settings.providerBaseUrl || runnerUrl, queueLimit);

  if(queue.full){
    res.setHeader('Retry-After', '30');
    return res.status(429).json({message: `SNEO is busy: ${queue.limit} requests are already waiting for the model. Try again in a minute.`});
  }

  const control = openControl();
  let leave = null;

  liveRuns.set(key, control);
  res.on('close', () => {
    if(!res.writableEnded){
      cancelControl(control);
    }
  });

  try {
    leave = await queue.enter(control.abort.signal);
    const agent = await runChat({body: {...body, chatId, image: null}, control, onEvent: null});
    return res.status(200).json({message: agent.answer, tools: agent.tools, thoughts: agent.thoughts, steps: agent.steps, usage: agent.usage, mode: agent.mode});
  } catch(err) {
    console.log('chat failed', err.message);
    return res.status(control.cancelled ? 499 : 500).json({message: control.cancelled ? 'Cancelled partway through.' : err.message || 'The message could not be completed. Try again.'});
  } finally {
    leave?.();

    if(liveRuns.get(key) === control){
      liveRuns.delete(key);
    }

    control.finish();
  }
});

export default router;
