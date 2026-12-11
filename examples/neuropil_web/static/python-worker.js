// Load WebAssembly only when this reviewer is selected.
importScripts('https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js');
const ready = (async()=>{
  const py = await loadPyodide({indexURL:'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/'});
  const response = await fetch('/gaps.py');
  if (!response.ok) throw Error('Could not load the Python gap reviewer.');
  py.runPython(await response.text());
  return py;
})();
self.onmessage = async ({data})=>{
  try {
    const py = await ready;
    py.globals.set('request_json',JSON.stringify(data));
    const mask = py.runPython("import json, base64\nr=json.loads(request_json)\nbase64.b64encode(suggest_gaps(base64.b64decode(r['probability']),base64.b64decode(r['labels']),r['width'],r['height'])).decode()");
    self.postMessage({draft:mask,reason:'Enclosed gaps with ambiguous pixels'});
  } catch (error) { self.postMessage({error:error.message}); }
};
