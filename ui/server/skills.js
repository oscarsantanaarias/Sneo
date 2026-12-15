import path from 'path';
import { mkdir, readdir, readFile, rm, writeFile } from 'fs/promises';
import { existsSync } from 'fs';
import { paths } from './config.js';

export const skillsDir = path.join(paths.dataDir, 'skills');

const textKinds = new Set(['.md', '.mdc', '.txt', '.json', '.yaml', '.yml', '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.css', '.html', '.svg']);
const largestFile = 1024 * 1024;
const largestRead = 60000;

const readFront = (text) => {
  const match = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(text);
  if(!match){
    return {fields: {}, body: text};
  }
  const fields = {};
  const lines = match[1].split(/\r?\n/);
  for(let index = 0; index < lines.length; index++){
    const pair = /^([A-Za-z_-]+)\s*:\s*(.*)$/.exec(lines[index]);
    if(!pair){
      continue;
    }
    let value = pair[2].trim();
    if(/^[>|][-+]?$/.test(value)){
      const block = [];
      while(index + 1 < lines.length && (/^\s+\S/.test(lines[index + 1]) || !lines[index + 1].trim())){
        block.push(lines[++index].trim());
      }
      value = block.join(value.startsWith('|') ? '\n' : ' ').trim();
    }
    fields[pair[1]] = value.replace(/^["']|["']$/g, '');
  }
  return {fields, body: text.slice(match[0].length)};
};

const safeName = (name) => String(name || '').toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64);

export const listSkills = async () => {
  if(!existsSync(skillsDir)){
    return [];
  }
  const skills = [];
  for(const entry of await readdir(skillsDir, {withFileTypes: true})){
    const main = path.join(skillsDir, entry.name, 'SKILL.md');
    if(!entry.isDirectory() || !existsSync(main)){
      continue;
    }
    const {fields} = readFront(await readFile(main, 'utf8'));
    skills.push({name: entry.name, description: fields.description || '', folder: path.join(skillsDir, entry.name)});
  }
  return skills;
};

const filesOf = async (folder, prefix = '') => {
  const found = [];
  for(const entry of await readdir(path.join(folder, prefix), {withFileTypes: true})){
    const relative = prefix ? `${prefix}/${entry.name}` : entry.name;
    if(entry.isDirectory()){
      found.push(...await filesOf(folder, relative));
      continue;
    }
    if(relative !== 'SKILL.md' && relative !== 'source.json'){
      found.push(relative);
    }
  }
  return found;
};

export const useSkill = async ({name, file} = {}) => {
  const skills = await listSkills();
  const wanted = safeName(name);
  const skill = skills.find(item => item.name === wanted) || skills.find(item => item.name.includes(wanted) && wanted);
  if(!skill){
    return {error: `No skill named "${name}". Installed: ${skills.map(item => item.name).join(', ') || 'none'}`};
  }
  if(file){
    const target = path.resolve(skill.folder, String(file));
    if(!target.startsWith(skill.folder + path.sep) || !existsSync(target)){
      return {error: `The skill "${skill.name}" has no file "${file}"`, files: await filesOf(skill.folder)};
    }
    const content = (await readFile(target, 'utf8')).replaceAll('<skill-dir>', skill.folder);
    return {skill: skill.name, folder: skill.folder, file, content: content.slice(0, largestRead), cut: content.length > largestRead};
  }
  const {body} = readFront(await readFile(path.join(skill.folder, 'SKILL.md'), 'utf8'));
  const instructions = body.replaceAll('<skill-dir>', skill.folder);
  return {skill: skill.name, folder: skill.folder, instructions: instructions.slice(0, largestRead), files: await filesOf(skill.folder), note: `Follow these instructions. The skill folder is ${skill.folder}: scripts it mentions live there, run them with that full path (node "${skill.folder}${path.sep}scripts${path.sep}name.mjs"). Read a listed file with use_skill name + file when the instructions point to it.`};
};

const github = async (url) => {
  const reply = await fetch(url, {headers: {'User-Agent': 'sneo-skills', Accept: 'application/vnd.github+json'}, signal: AbortSignal.timeout(30000)});
  if(!reply.ok){
    throw new Error(`GitHub answered ${reply.status} for ${url}`);
  }
  return reply;
};

export const installSkills = async ({url} = {}) => {
  const match = /github\.com\/([\w.-]+)\/([\w.-]+?)(?:\.git)?(?:\/tree\/([^/]+)\/?(.*))?\/?$/i.exec(String(url || '').trim());
  if(!match){
    return {error: 'Give a GitHub link like https://github.com/owner/repo'};
  }
  const [, owner, repo, branchAsked, inside] = match;
  const info = await (await github(`https://api.github.com/repos/${owner}/${repo}`)).json();
  const branch = branchAsked || info.default_branch || 'main';
  const tree = await (await github(`https://api.github.com/repos/${owner}/${repo}/git/trees/${encodeURIComponent(branch)}?recursive=1`)).json();
  const blobs = (tree.tree || []).filter(item => item.type === 'blob' && !item.path.includes('node_modules/'));
  const roots = blobs
    .filter(item => item.path === 'SKILL.md' || item.path.endsWith('/SKILL.md'))
    .map(item => item.path.slice(0, -'SKILL.md'.length).replace(/\/$/, ''))
    .filter(root => !inside || root === inside || root.startsWith(inside + '/') || inside.startsWith(root));
  if(!roots.length){
    return {error: `No SKILL.md found in ${owner}/${repo}`};
  }
  const installed = [];
  for(const root of roots){
    const prefix = root ? root + '/' : '';
    const mainText = await (await github(`https://raw.githubusercontent.com/${owner}/${repo}/${branch}/${prefix}SKILL.md`)).text();
    const name = safeName(readFront(mainText).fields.name || path.basename(root) || repo);
    const folder = path.join(skillsDir, name);
    await rm(folder, {recursive: true, force: true});
    await mkdir(folder, {recursive: true});
    await writeFile(path.join(folder, 'SKILL.md'), mainText);
    const nested = roots.filter(other => other !== root && other.startsWith(prefix));
    const extras = blobs.filter(item => item.path.startsWith(prefix) && item.path !== prefix + 'SKILL.md'
      && !nested.some(other => item.path.startsWith(other + '/'))
      && textKinds.has(path.extname(item.path).toLowerCase()) && (item.size || 0) <= largestFile);
    for(const extra of extras){
      const relative = extra.path.slice(prefix.length);
      const target = path.resolve(folder, relative);
      if(!target.startsWith(folder + path.sep)){
        continue;
      }
      await mkdir(path.dirname(target), {recursive: true});
      await writeFile(target, await (await github(`https://raw.githubusercontent.com/${owner}/${repo}/${branch}/${extra.path}`)).text());
    }
    await writeFile(path.join(folder, 'source.json'), JSON.stringify({url: `https://github.com/${owner}/${repo}`, branch, path: root, installedAt: new Date().toISOString()}, null, 2));
    installed.push({name, files: extras.length + 1});
  }
  return {installed};
};

export const removeSkill = async ({name} = {}) => {
  const folder = path.join(skillsDir, safeName(name));
  if(!safeName(name) || !existsSync(path.join(folder, 'SKILL.md'))){
    return {error: `No skill named "${name}"`};
  }
  await rm(folder, {recursive: true, force: true});
  return {removed: safeName(name)};
};

export const installedSkillsBlock = async () => {
  const skills = await listSkills();
  if(!skills.length){
    return '';
  }
  const lines = skills.map(skill => `- ${skill.name}: ${skill.description.slice(0, 300)}`).join('\n');
  return `\n\nINSTALLED SKILLS (expert instructions). Before work one of them covers (for example designing or styling a web page or UI), call use_skill with its name, then follow what it says:\n${lines}`;
};
