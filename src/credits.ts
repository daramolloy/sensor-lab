import '@fontsource-variable/inter';
import './style.css';
import samples from './data/samples.json';

const list = document.getElementById('credits')!;
for (const s of samples) {
  const li = document.createElement('li');
  const c = s.credit;
  li.innerHTML = `<img src="${import.meta.env.BASE_URL + s.file}" alt="${s.alt}" loading="lazy" />
    <div><strong>${s.title}</strong><br />
    Flickr photo <a href="${c.flickrUrl}">${c.flickrPhotoId}</a> (via <a href="${c.cocoUrl}">COCO ${s.id}</a>), licence <a href="${c.licenceUrl}">${c.licence}</a>.
    ${s.gt.length} ground-truth boxes.</div>`;
  list.append(li);
}
