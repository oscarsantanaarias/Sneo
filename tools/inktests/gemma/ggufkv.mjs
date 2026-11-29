import { openSync, readSync } from 'fs'
const path = process.argv[2]
const fd = openSync(path, 'r')
let buf = Buffer.alloc(64 << 20)
readSync(fd, buf, 0, buf.length, 0)
let o = 0
const u32 = () => { const v = buf.readUInt32LE(o); o += 4; return v }
const u64 = () => { const v = buf.readBigUInt64LE(o); o += 8; return v }
const str = () => { const n = Number(u64()); const s = buf.toString('utf8', o, o + n); o += n; return s }
const magic = buf.toString('ascii', 0, 4); o = 4
const ver = u32(), nTensors = Number(u64()), nKv = Number(u64())
console.log(`magic ${magic} version ${ver} tensors ${nTensors} kv ${nKv}`)
const readVal = (t) => {
  switch(t){
    case 0: return buf.readUInt8(o++)
    case 1: return buf.readInt8(o++)
    case 2: { const v = buf.readUInt16LE(o); o += 2; return v }
    case 3: { const v = buf.readInt16LE(o); o += 2; return v }
    case 4: return u32()
    case 5: { const v = buf.readInt32LE(o); o += 4; return v }
    case 6: { const v = buf.readFloatLE(o); o += 4; return v }
    case 7: return buf.readUInt8(o++) !== 0
    case 8: return str()
    case 9: { const et = u32(); const n = Number(u64()); const a = []; for(let i = 0; i < n; i++) a.push(readVal(et)); return a }
    case 10: return Number(u64())
    case 11: { const v = buf.readBigInt64LE(o); o += 8; return Number(v) }
    case 12: { const v = buf.readDoubleLE(o); o += 8; return v }
  }
  throw new Error('tipo ' + t)
}
const kv = {}
for(let i = 0; i < nKv; i++){
  const k = str(), t = u32()
  const v = readVal(t)
  kv[k] = v
}
const skip = /tokenizer\.ggml\.(tokens|scores|token_type|merges)/
for(const [k, v] of Object.entries(kv)){
  if(skip.test(k)){ console.log(`${k} = [${Array.isArray(v) ? v.length : '?'} items]`); continue }
  const s = Array.isArray(v) ? (v.length > 60 ? `[${v.length} items] ${v.slice(0, 60).join(' ')}` : `[${v.join(' ')}]`) : String(v)
  console.log(`${k} = ${s}`)
}
