import fs from 'node:fs';
import path from 'node:path';

const distDir = path.resolve('dist');
const htmlPath = path.join(distDir, 'index.html');
let html = fs.readFileSync(htmlPath, 'utf8');

// Inline CSS link tags
html = html.replace(/<link[^>]+rel="stylesheet"[^>]+href="([^"]+)"[^>]*>/g, (_, href) => {
  const cssFile = path.join(distDir, href.replace(/^\//, ''));
  const css = fs.readFileSync(cssFile, 'utf8');
  return `<style>\n${css}\n</style>`;
});

// Inline module script tags (escape </script inside JS string literals safely)
html = html.replace(/<script[^>]+type="module"[^>]+src="([^"]+)"[^>]*><\/script>/g, (_, src) => {
  const jsFile = path.join(distDir, src.replace(/^\//, ''));
  const js = fs.readFileSync(jsFile, 'utf8').replace(/<\/script/gi, '<\\/script');
  return `<script type="module">\n${js}\n</script>`;
});

const outPath = path.join(distDir, 'veloframe-standalone.html');
fs.writeFileSync(outPath, html, 'utf8');
console.log(`Built standalone HTML: ${outPath} (${(html.length / 1024).toFixed(1)} kB)`);
