// Fails if any commit in the history ever added an audio file other than the
// seven CC0 demo clips in web/clips, or any file large enough to be a dataset.
import { execFileSync } from 'node:child_process';

const allowed = /^web\/clips\/(construction|music|traffic|dog|voices|alarm|aircraft)\.wav$/;
const audio = /\.(wav|ogg|flac|mp3|m4a|aiff?|opus|webm)$/i;
const out = execFileSync(
  'git',
  ['log', '--all', '--diff-filter=A', '--name-only', '--pretty=format:'],
  {
    encoding: 'utf8',
    maxBuffer: 1 << 28,
  },
);
const added = [...new Set(out.split('\n').filter(Boolean))];
const bad = added.filter((f) => audio.test(f) && !allowed.test(f));
if (bad.length > 0) {
  console.error(`audio files in the history that are not the demo clips:\n${bad.join('\n')}`);
  process.exit(1);
}
const sizes = execFileSync('git', ['rev-list', '--all', '--objects'], {
  encoding: 'utf8',
  maxBuffer: 1 << 28,
})
  .split('\n')
  .filter((line) => line.includes(' '))
  .map((line) => line.split(' ')[0]);
const info = execFileSync('git', ['cat-file', '--batch-check=%(objectsize) %(objectname)'], {
  input: sizes.join('\n'),
  encoding: 'utf8',
  maxBuffer: 1 << 28,
});
const big = info.split('\n').filter((line) => Number(line.split(' ')[0]) > 8 * 1024 * 1024);
if (big.length > 0) {
  console.error(`objects over 8 MB in the history:\n${big.join('\n')}`);
  process.exit(1);
}
console.log(
  `${added.length} files ever added; audio: ${added.filter((f) => audio.test(f)).length} (the demo clips); nothing over 8 MB`,
);
