// SPDX-License-Identifier: MIT
// Prebuilt-frida test: Interceptor call counts for w1/w2 kernels.
const m = Process.mainModule;
const counts = {};
for (const name of ['dot', 'axpy', 'copy', 'fib']) {
  const sym = m.enumerateSymbols().find(s => s.name === name);
  counts[name] = 0;
  Interceptor.attach(sym.address, { onEnter() { counts[name]++; } });
}
Interceptor.attach(Module.getGlobalExportByName('exit'), {
  onEnter() { send({ counts, frida: Frida.version, runtime: Script.runtime }); recv('ack', () => {}).wait(); }
});
