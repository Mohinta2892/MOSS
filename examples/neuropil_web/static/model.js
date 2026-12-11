// A small texture classifier can learn from sparse brush labels in a short browser session.
const FEATURES = 5;
function texture(raw, w, h) {
  const pitch = w + 1, sum = new Float64Array(pitch * (h + 1)), square = sum.slice();
  const out = new Float32Array(w * h * FEATURES);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = raw[y*w+x] / 255, i = (y+1)*pitch+x+1;
      sum[i] = p + sum[i-1] + sum[i-pitch] - sum[i-pitch-1];
      square[i] = p*p + square[i-1] + square[i-pitch] - square[i-pitch-1];
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let i = (y*w+x)*FEATURES;
      out[i++] = raw[y*w+x] / 255;
      for (const r of [2, 8]) {
        const left = Math.max(0,x-r), right = Math.min(w,x+r+1);
        const top = Math.max(0,y-r), bottom = Math.min(h,y+r+1);
        const n = (right-left)*(bottom-top);
        const avg = a => (a[bottom*pitch+right]-a[bottom*pitch+left]-a[top*pitch+right]+a[top*pitch+left])/n;
        const mean = avg(sum);
        out[i++] = mean;
        out[i++] = Math.sqrt(Math.max(0,avg(square)-mean*mean))*4;
      }
    }
  }
  return out;
}
function network() {
  const m = tf.sequential();
  m.add(tf.layers.dense({inputShape:[FEATURES],units:16,activation:'relu'}));
  m.add(tf.layers.dense({units:1,activation:'sigmoid'}));
  m.compile({optimizer:tf.train.adam(0.01),loss:'binaryCrossentropy'});
  return m;
}
function predict(m, tile) {
  return tf.tidy(() => m.predict(tf.tensor2d(tile.features,[tile.raw.length,FEATURES])).dataSync().slice());
}
function entropy(p) {
  return p <= 0 || p >= 1 ? 0 : -p*Math.log2(p)-(1-p)*Math.log2(1-p);
}
async function fit(model, annotations, readTile) {
  const samples = [[],[]], seen = [0,0], limit = 2048;
  for (const [key, encoded] of Object.entries(annotations)) {
    const labels = decode(encoded), tile = await readTile(JSON.parse(key));
    for (let i = 0; i < labels.length; i++) {
      if (!labels[i]) continue;
      const c = labels[i] === 1 ? 1 : 0;
      const count = ++seen[c], j = count <= limit ? count-1 : Math.floor(Math.random()*count);
      if (j < limit) samples[c][j] = tile.features.slice(i*FEATURES,(i+1)*FEATURES);
    }
  }
  const n = Math.min(...samples.map(a=>a.length));
  if (!n) throw Error('Paint some neuropil and some background before training.');
  tf.util.shuffle(samples[0]);
  tf.util.shuffle(samples[1]);
  const features = new Float32Array(2*n*FEATURES), labels = new Float32Array(2*n);
  for (let i=0; i<n; i++) for (const c of [0,1]) {
    features.set(samples[c][i],(2*i+c)*FEATURES);
    labels[2*i+c]=c;
  }
  const xs=tf.tensor2d(features,[2*n,FEATURES]), ys=tf.tensor2d(labels,[2*n,1]);
  try {
    await model.fit(xs,ys,{epochs:8,batchSize:64,shuffle:true,verbose:0,yieldEvery:'epoch'});
  } finally { xs.dispose(); ys.dispose(); }
}
function weights(model) {
  return model.getWeights().map(t=>Array.from(t.dataSync()));
}
function restore(model, values) {
  const shapes = model.weights.map(w=>w.shape);
  if (!Array.isArray(values) || values.length !== shapes.length) throw Error('Incompatible model.');
  tf.tidy(()=>{
    const tensors = shapes.map((s,i)=>{
      if (!Array.isArray(values[i]) || values[i].length !== s.reduce((a,b)=>a*b,1) ||
          !values[i].every(Number.isFinite)) throw Error('Invalid model weights.');
      return tf.tensor(values[i],s);
    });
    model.setWeights(tensors);
  });
}
function encode(a) { return btoa(String.fromCharCode(...a)); }
function decode(s) { return Uint8Array.from(atob(s),c=>c.charCodeAt(0)); }
