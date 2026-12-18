import fs from 'fs/promises';
import path from 'path';
import { paths } from './config.js';

// lo que cada visita le pide al modelo y lo que contesta, una linea por peticion
const logFile = () => path.join(paths.dataDir, 'share-log.jsonl');
const logLimit = 20 * 1024 * 1024;
const clip = value => String(value || '').slice(0, 20000);

const parse = text => {
  try {
    return JSON.parse(text);
  } catch(e) {
    return null;
  }
};

const textOf = content => {
  if(typeof content === 'string'){
    return content;
  }

  return (Array.isArray(content) ? content : []).map(part => {
    if(part.type === 'tool_use') return `[tool ${part.name}] ${JSON.stringify(part.input)}`;
    if(part.type === 'tool_result') return `[tool result] ${textOf(part.content)}`;
    return part.text || '';
  }).filter(Boolean).join('\n');
};

// solo lo nuevo desde la ultima respuesta, el agente manda toda la charla cada vez
export const askedOf = body => {
  const messages = Array.isArray(parse(body)?.messages) ? parse(body).messages : [];
  const last = messages.map(item => item.role).lastIndexOf('assistant');
  return clip(messages.slice(last + 1).filter(item => item.role !== 'system').map(item => item.role === 'tool' ? `[tool result] ${textOf(item.content)}` : textOf(item.content)).join('\n'));
};

export const answerOf = raw => {
  const lines = raw.split(/\r?\n/).filter(line => line.startsWith('data:'));
  const events = lines.length ? lines.map(line => parse(line.slice(5))).filter(Boolean) : [parse(raw)].filter(Boolean);
  let text = '';

  for(const event of events){
    const choice = event.choices?.[0];
    const message = choice?.delta || choice?.message;

    if(message){
      text += textOf(message.content);

      for(const call of message.tool_calls || []){
        text += `${call.function?.name ? `\n[tool ${call.function.name}] ` : ''}${call.function?.arguments || ''}`;
      }
    } else if(event.type === 'content_block_start' && event.content_block?.type === 'tool_use'){
      text += `\n[tool ${event.content_block.name}] `;
    } else if(event.type === 'content_block_delta'){
      text += event.delta?.text || event.delta?.partial_json || '';
    } else if(Array.isArray(event.content)){
      text += textOf(event.content);
    }
  }

  return clip(text || raw);
};

let writing = Promise.resolve();

export const writeShareLog = entry => {
  writing = writing.then(async () => {
    await fs.mkdir(paths.dataDir, {recursive: true});
    const size = await fs.stat(logFile()).then(info => info.size).catch(() => 0);

    if(size > logLimit){
      await fs.rename(logFile(), `${logFile()}.old`);
    }

    await fs.appendFile(logFile(), `${JSON.stringify(entry)}\n`, 'utf8');
  }).catch(e => console.log('share log failed', e.message));
  return writing;
};

export const readShareLog = async (count = 200) => {
  const text = await fs.readFile(logFile(), 'utf8').catch(() => '');
  return text.split('\n').filter(Boolean).slice(-count).map(parse).filter(Boolean);
};
