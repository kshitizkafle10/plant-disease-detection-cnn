import * as tf from '@tensorflow/tfjs';
import jpeg from 'jpeg-js';
import fs from 'node:fs';
import path from 'node:path';

const modelDir = process.argv[2];
const trainingDir = process.argv[3];
const classes = [
  ['Early Blight', 'Tomato_Early_blight'],
  ['Late Blight', 'Tomato_Late_blight'],
  ['Healthy', 'Tomato_healthy'],
];

const modelJson = JSON.parse(
  fs.readFileSync(path.join(modelDir, 'model.json'), 'utf8'),
);
const weightSpecs = modelJson.weightsManifest.flatMap((group) => group.weights);
const weightBuffers = modelJson.weightsManifest.flatMap((group) =>
  group.paths.map((file) => fs.readFileSync(path.join(modelDir, file))),
);
const weightData = Buffer.concat(weightBuffers).buffer;

const handler = {
  load: async () => ({
    modelTopology: modelJson.modelTopology,
    weightSpecs,
    weightData,
    format: modelJson.format,
    generatedBy: modelJson.generatedBy,
    convertedBy: modelJson.convertedBy,
    signature: modelJson.signature,
  }),
};

const model = await tf.loadGraphModel(handler);
console.log('Converted graph model loaded');

for (const [label, folder] of classes) {
  const file = fs
    .readdirSync(path.join(trainingDir, folder))
    .filter((name) => /\.jpe?g$/i.test(name))
    .sort()[0];
  const decoded = jpeg.decode(
    fs.readFileSync(path.join(trainingDir, folder, file)),
    { useTArray: true },
  );
  const rgba = tf.tensor3d(
    decoded.data,
    [decoded.height, decoded.width, 4],
    'int32',
  );
  const rgb = tf.slice(rgba, [0, 0, 0], [-1, -1, 3]);
  const input = tf.image
    .resizeBilinear(rgb, [256, 256])
    .expandDims(0)
    .toFloat();
  const output = model.execute(input);
  const probabilities = Array.from(await output.data());
  const predicted = classes[probabilities.indexOf(Math.max(...probabilities))][0];
  console.log(
    `${label}: predicted ${predicted} | ` +
      probabilities.map((value) => value.toFixed(4)).join(', '),
  );
  tf.dispose([rgba, rgb, input, output]);
}
