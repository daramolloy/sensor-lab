import '@fontsource-variable/inter';
import './style.css';
import samples from './data/samples.json';

const list = document.getElementById('credits')!;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
for (const s of samples) {
  const li = document.createElement('li');
  li.dataset.id = s.id;
  const c = s.credit;
  const author = c.authorUrl ? `<a href="${esc(c.authorUrl)}"><span class="author">${esc(c.author)}</span></a>` : `<span class="author">${esc(c.author)}</span>`;
  li.innerHTML = `<img src="${import.meta.env.BASE_URL + s.file}" alt="${esc(s.alt)}" loading="lazy" />
    <div><strong>${esc(s.title)}</strong><br />
    “${esc(c.photoTitle)}” by ${author}, <a class="source" href="${esc(c.sourceUrl)}">original photo on Flickr</a> (${esc(c.dataset)}).
    Licence <a class="licence" href="${esc(c.licenceUrl)}">${esc(c.licence)}</a>.
    ${s.gt.length} ground-truth boxes.</div>`;
  list.append(li);
}
