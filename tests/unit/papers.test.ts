// Corrections from the papers review (T0565 section 6): presets, stories and controls.
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { DEFAULTS, PRESETS, cameraOf } from '../../src/pipeline/params';
import { systemMtf } from '../../src/pipeline/camera';

const preset = (id: string) => {
  const p = PRESETS.find((x) => x.id === id);
  if (!p) throw new Error(`no preset ${id}`);
  return p;
};
const root = join(import.meta.dirname, '../..');

describe('paper corrections (T0565 section 6)', () => {
  it('Tuned for AI keeps mild sharpening (EI24: moderate edge enhancement raised AP in 4 of 5 models)', () => {
    const p = preset('for-ai');
    expect(p.params.isp.sharpen).toBe(true);
    expect(p.params.isp.sharpenAmount).toBeCloseTo(0.4, 9);
    expect(p.story).toMatch(/only mild sharpening/);
    expect(p.story).not.toMatch(/no sharpening/);
  });

  it('Over-sharpened: contrast and sharpening carry the story, saturation reduced to 1.2', () => {
    const p = preset('over-sharpened');
    expect(p.params.isp.saturation).toBeCloseTo(1.2, 9);
    expect(p.story).toMatch(/ranked heavy sharpening and contrast boosts among the worst settings/);
    expect(p.story).toMatch(/mild boost can help/);
  });

  it('Night says low light is an extrapolation and does not claim the papers show confidence falling', () => {
    const p = preset('night');
    expect(p.story).toMatch(/recorded in daylight; low light is the demo's extrapolation/);
    expect(p.story).not.toMatch(/confidence falls/);
  });

  it('lens ladder presets hit the MTF50 values of the lens-blur paper (centre, system MTF, within 5 %)', () => {
    const targets: [string, number][] = [['ladder-good', 0.22], ['ladder-nominal', 0.121], ['ladder-defocused', 0.084], ['ladder-bad', 0.041]];
    for (const [id, t] of targets) {
      const p = preset(id);
      const o = p.params.optics;
      const m = systemMtf(o, cameraOf(p.params), { field: o.field, corner: o.corner, astig: o.astig }, 'centre', o.diffraction);
      expect(Math.abs(m.mtf50 - t) / t, `${id} MTF50 ${m.mtf50.toFixed(4)}`).toBeLessThan(0.05);
      expect(p.story).toMatch(/lens-blur paper/);
    }
  });

  it('gamma exponent control: default 0.45 (the ISP study default), range 0.1-2.0', () => {
    expect(DEFAULTS.isp.gammaExp).toBe(0.45);
    const main = readFileSync(join(root, 'src/main.ts'), 'utf8');
    expect(main).toMatch(/path: 'gammaExp'[^\n]*min: 0\.1, max: 2/);
  });

  it('confidence caption warns that mean confidence can rise as images degrade', () => {
    const html = readFileSync(join(root, 'index.html'), 'utf8');
    expect(html).toMatch(/Mean confidence can rise as an image is blurred or denoised/);
  });

  it('writeup: related papers fixed, findings paragraph, limits', () => {
    const w = readFileSync(join(root, 'docs/writeup.md'), 'utf8');
    expect(w).toMatch(/10\.2352\/ei\.2024\.36\.9\.iqsp-257/);
    expect(w).not.toMatch(/researchgate/i);
    expect(w).toMatch(/B\. Deegan, D\. Molloy et al\., \[The Influence of Image Capture and Processing on MTF/);
    expect(w).toMatch(/10\.3390\/s24165135/);
    expect(w).toMatch(/10\.1109\/OJVT\.2025\.3648251/); // G-MIND
    expect(w).toMatch(/10\.1109\/OJVT\.2025\.3566251/); // rain paper DOI
    expect(w).toMatch(/What my papers found/);
    expect(w).not.toMatch(/TODO: add a sentence on what the papers found/);
    expect(w).toMatch(/No motion blur or rolling shutter, so the exposure-versus-gain trade-off is only half modelled/);
    expect(w).toMatch(/YOLOX-nano[^.]*(in neither|not one of the models)/);
  });
});
