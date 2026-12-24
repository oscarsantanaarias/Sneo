// velocidad de lo que el motor hace ahora, tambien cuando lo pide otro programa
export const liveSpeed = (live) => {
  if(!live?.stage) return null;
  const done = Number(live.stage === 'reading' ? live.read : live.written) || 0;
  return {
    reading: live.stage === 'reading',
    done,
    fresh: Number(live.fresh || 0),
    speed: live.ms > 0 ? done * 1000 / live.ms : 0,
    promptSpeed: live.readMs > 0 ? live.fresh * 1000 / live.readMs : 0
  };
};
