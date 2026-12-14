import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ============================================================================
// Constants & Scientific Palettes
// ============================================================================
const NT_META = {
  acetylcholine: { label: 'Acetilcolina (ACh)', short: 'ACh', color: '#38BDF8', role: 'Excitatório' },
  glutamate:     { label: 'Glutamato (Glu)',    short: 'Glu', color: '#F97316', role: 'Inibitório (GluClα)' },
  gaba:          { label: 'GABA',               short: 'GABA', color: '#F43F5E', role: 'Inibitório' },
  dopamine:      { label: 'Dopamina (DA)',      short: 'DA', color: '#FACC15', role: 'Neuromodulador' },
  serotonin:     { label: 'Serotonina (5-HT)',  short: '5-HT', color: '#C084FC', role: 'Neuromodulador' },
  octopamine:    { label: 'Octopamina (OA)',    short: 'OA', color: '#84CC16', role: 'Neuromodulador' },
  unknown:       { label: 'Desconhecido',       short: 'N/D', color: '#64748B', role: 'Indefinido' },
};

const NT_ORDER = ['acetylcholine', 'glutamate', 'gaba', 'dopamine', 'serotonin', 'octopamine', 'unknown'];

const VALID_DISPLAY_MODES = new Set(['constellation', 'hybrid', 'volumetric', 'wireframe', 'pulse']);
const VALID_COLOR_MODES = new Set(['anatomy', 'nt', 'experiment']);

// Inferno scientific colormap stops (t in 0..1)
const INFERNO_STOPS = [
  [0.00, [11, 6, 29]],
  [0.20, [66, 10, 104]],
  [0.42, [147, 38, 103]],
  [0.64, [221, 81, 58]],
  [0.84, [252, 165, 10]],
  [1.00, [252, 255, 164]],
];

function sampleInferno(t) {
  const v = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  for (let i = 0; i < INFERNO_STOPS.length - 1; i++) {
    const [t0, c0] = INFERNO_STOPS[i];
    const [t1, c1] = INFERNO_STOPS[i + 1];
    if (v >= t0 && v <= t1) {
      const f = (v - t0) / Math.max(1e-6, t1 - t0);
      const r = (c0[0] + (c1[0] - c0[0]) * f) / 255;
      const g = (c0[1] + (c1[1] - c0[1]) * f) / 255;
      const b = (c0[2] + (c1[2] - c0[2]) * f) / 255;
      return new THREE.Color(r, g, b);
    }
  }
  return new THREE.Color(0xfc / 255, 0xff / 255, 0xa4 / 255);
}

function infernoHex(t) {
  return '#' + sampleInferno(t).getHexString();
}

// ============================================================================
// Adaptive Dissection Presets (Brain + Whole-CNS)
// ============================================================================
const DISSECTION_PRESETS = {
  all: { label: 'Mostrar Tudo' },
  no_optic: {
    label: 'Esconder Lobos Ópticos',
    hideLobes: new Set(['optic_lobe']),
  },
  inner_core: {
    label: 'Apenas Núcleo Interno',
    showRegions: new Set([
      'mb_kenyon_cells', 'mb_output_neurons', 'mb_dopaminergic_modulatory',
      'cx_columnar_compass', 'cx_ring_tangential', 'cx_anterior_visual_tubu',
      'olf_antennal_lobe', 'olf_lateral_horn',
    ]),
  },
  motor_descending: {
    label: 'Vias Motoras & Desc.',
    showRegions: new Set([
      'out_descending', 'out_motor', 'out_endocrine',
      'cx_columnar_compass', 'cx_ring_tangential', 'cx_anterior_visual_tubu',
    ]),
  },
  left_only: { label: 'Hemisfério Esquerdo', sideFilter: 'left' },
  right_only: { label: 'Hemisfério Direito', sideFilter: 'right' },
  // Whole-CNS (Brain + VNC) presets
  brain_only: {
    label: 'Apenas Cérebro',
    cnsOnly: true,
    hideLobePrefix: 'vnc_',
  },
  vnc_only: {
    label: 'Apenas Medula (VNC)',
    cnsOnly: true,
    showLobePrefix: 'vnc_',
  },
  brain_vnc_bridge: {
    label: 'Ponte Cérebro ↔ VNC',
    cnsOnly: true,
    showRegions: new Set(['out_descending', 'vnc_ascending_tracts']),
    showLobes: new Set(['vnc_leg_motor_circuits', 'vnc_wing_flight_circuits']),
  },
};

// ============================================================================
// Custom GLSL Shaders (Constellation Starfield, Filaments & Action Pulses)
// ============================================================================
const STAR_VERTEX_SHADER = `
  attribute vec3 aColor;
  attribute float aDegree;
  attribute float aSeed;
  attribute float aAlpha;

  uniform float uTime;
  uniform float uStarScale;
  uniform float uPixelRatio;
  uniform float uModeDim;
  uniform vec3 uClipEnabled;
  uniform vec3 uClipValues;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vDegree;
  varying float vShimmer;

  void main() {
    if (aAlpha <= 0.001 ||
        (uClipEnabled.x > 0.5 && position.x > uClipValues.x) ||
        (uClipEnabled.y > 0.5 && position.y > uClipValues.y) ||
        (uClipEnabled.z > 0.5 && position.z > uClipValues.z)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vAlpha = 0.0;
      vColor = vec3(0.0);
      vDegree = 0.0;
      vShimmer = 0.0;
      return;
    }

    vColor = aColor;
    vDegree = aDegree;
    vAlpha = aAlpha * uModeDim;

    float shimmer = 0.90 + 0.10 * sin(uTime * (1.7 + aSeed * 2.4) + aSeed * 62.8318);
    vShimmer = shimmer;

    float hubBoost = 0.68 + 1.45 * pow(aDegree, 1.15);
    float highlightBoost = aAlpha > 1.12 ? 1.32 : (aAlpha < 0.35 ? 0.72 : 1.0);

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float depthScale = 480.0 / max(90.0, -mvPosition.z);
    float ptSize = (5.4 * hubBoost * highlightBoost * uStarScale) * depthScale * uPixelRatio;

    gl_PointSize = clamp(ptSize, 1.8, 44.0);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const STAR_FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vAlpha;
  varying float vDegree;
  varying float vShimmer;

  void main() {
    if (vAlpha <= 0.001) discard;
    vec2 uv = gl_PointCoord - vec2(0.5);
    float dist = length(uv) * 2.0;
    if (dist > 1.0) discard;

    // White-hot pinpoint core + vivid group-colored halo + soft nebula aura
    float core = exp(-dist * dist * 16.5);
    float mid  = exp(-dist * dist * 4.4);
    float aura = pow(max(0.0, 1.0 - dist), 2.35) * 0.52;

    vec3 hotCore = mix(vColor, vec3(1.0, 0.99, 0.96), 0.70 * core);
    vec3 col = hotCore * (core * 1.18 + mid * 0.88) + vColor * aura;
    col *= (0.92 + 0.36 * vDegree);

    float alpha = (core * 0.96 + mid * 0.56 + aura * 0.36) * vAlpha * vShimmer;
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
  }
`;

const FILAMENT_VERTEX_SHADER = `
  attribute vec3 aColor;
  attribute float aWeight;
  attribute float aAlpha;

  varying vec3 vColor;
  varying float vWeight;
  varying float vAlpha;

  void main() {
    vColor = aColor;
    vWeight = aWeight;
    vAlpha = aAlpha;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FILAMENT_FRAGMENT_SHADER = `
  uniform float uFilamentGlow;
  uniform float uModeDim;

  varying vec3 vColor;
  varying float vWeight;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.001 || uFilamentGlow <= 0.001) discard;
    float baseAlpha = (0.022 + 0.088 * vWeight) * uFilamentGlow * uModeDim * vAlpha;
    vec3 col = vColor * (0.88 + 0.38 * vWeight);
    gl_FragColor = vec4(col, clamp(baseAlpha, 0.0, 0.88));
  }
`;

const PULSE_VERTEX_SHADER = `
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aAlpha;

  uniform float uPixelRatio;
  uniform vec3 uClipEnabled;
  uniform vec3 uClipValues;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    if (aAlpha <= 0.001 ||
        (uClipEnabled.x > 0.5 && position.x > uClipValues.x) ||
        (uClipEnabled.y > 0.5 && position.y > uClipValues.y) ||
        (uClipEnabled.z > 0.5 && position.z > uClipValues.z)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      vAlpha = 0.0;
      vColor = vec3(0.0);
      return;
    }

    vColor = aColor;
    vAlpha = aAlpha;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float depthScale = 520.0 / max(90.0, -mvPosition.z);
    gl_PointSize = clamp(aSize * depthScale * uPixelRatio, 3.0, 52.0);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const PULSE_FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    if (vAlpha <= 0.001) discard;
    vec2 uv = gl_PointCoord - vec2(0.5);
    float dist = length(uv) * 2.0;
    if (dist > 1.0) discard;

    float core = exp(-dist * dist * 13.0);
    float halo = exp(-dist * dist * 3.0) * 0.72;
    vec3 col = mix(vColor, vec3(1.0, 1.0, 0.98), 0.78 * core) * (core * 1.4 + halo);
    float alpha = (core + halo * 0.75) * vAlpha;
    gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
  }
`;

// ============================================================================
// Application State
// ============================================================================
const state = {
  atlasIndex: null,
  currentAtlasId: null,
  manifest: null,
  meshesIndex: null,
  tractsData: null,
  experimentsData: null,
  neuronsMeta: null,
  neuronsRaw: null,      // { basePositions, dynPositions, regionIdx, ntIdx, sideIdx, degree, count }
  edgesRaw: null,        // { srcIdx, dstIdx, weightNorm, polarity, count } (sorted by weightNorm desc)

  // Lookup maps
  lobeById: new Map(),
  regionById: new Map(),
  regionIndexById: new Map(),
  hasVnc: false,

  // Visual / Interaction state
  displayMode: 'constellation', // 'constellation' | 'hybrid' | 'volumetric' | 'wireframe' | 'pulse'
  colorMode: 'anatomy',         // 'anatomy' | 'nt' | 'experiment'
  activeExperimentId: null,
  selectedRegionId: null,
  hoveredRegionId: null,
  activePreset: 'all',
  sideFilter: 'all',            // 'all' | 'left' | 'right'
  hiddenRegions: new Set(),
  expandedLobes: new Set(['optic_lobe', 'mushroom_body', 'central_complex', 'motor_output_endocrine', 'vnc_leg_motor_circuits']),
  searchQuery: '',
  connTab: 'in',

  // Constellation controls
  starScale: 1.0,        // 0.4 .. 2.2
  filamentGlow: 0.65,    // 0.0 .. 1.0
  showHalo: true,        // subtle 6% anatomical ghost shell in constellation/pulse
  autoOrbit: false,

  // Dissection sliders
  explode: 0.0,          // 0..1
  opacity: 0.92,         // 0.15..1
  clip: {
    x: { enabled: false, value: 420 },
    y: { enabled: false, value: 220 },
    z: { enabled: false, value: 160 },
  },

  // Overlays
  showTracts: false,
  topNTracts: 40,
  showGrid: true,

  // Geometry center & bounds
  brainCenter: new THREE.Vector3(0, 0, 0),
  brainRadius: 420,
  brainDims: [820, 400, 280],

  // Initial URL params (applied once on first load)
  urlParams: new URLSearchParams(window.location.search),
  urlApplied: false,
};

// ============================================================================
// Three.js Globals
// ============================================================================
let renderer, scene, camera, controls;
let brainGroup, tractsGroup, referenceGrid;
let neuronsPoints = null;
let constellationLines = null;
let pulsePoints = null;
let pulseAgents = []; // { kind: 'tract'|'edge', curve?, edgeIndex?, srcRegionId, dstRegionId, phase, baseSpeed, polarity, color: THREE.Color }

let submeshEntries = []; // { meta, mesh, material, basePos: Vector3, explodeDir: Vector3 }
let submeshByKey = new Map();
let tractEntries = [];   // { tract, curves: CatmullRomCurve3[], meshes: [] }

// Clipping planes (normal points toward kept half-space)
const clipPlaneX = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 420);
const clipPlaneY = new THREE.Plane(new THREE.Vector3(0, -1, 0), 220);
const clipPlaneZ = new THREE.Plane(new THREE.Vector3(0, 0, -1), 160);

// Camera animation state
const camAnim = {
  active: false,
  startPos: new THREE.Vector3(),
  endPos: new THREE.Vector3(),
  startTarget: new THREE.Vector3(),
  endTarget: new THREE.Vector3(),
  t: 0,
  duration: 0.45,
};

// Raycasting
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2(-99, -99);
let isPointerDown = false;
let pointerDownPos = { x: 0, y: 0 };

// Scratch objects to avoid GC in animation loop
const _tmpVec = new THREE.Vector3();
const _tmpCol = new THREE.Color();

// ============================================================================
// Formatting Helpers
// ============================================================================
const fmtInt = (n) => (n == null || Number.isNaN(n) ? '—' : Math.round(n).toLocaleString('pt-BR'));
const fmtCompact = (n) => {
  if (n == null || Number.isNaN(n)) return '—';
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2).replace('.', ',') + 'M';
  if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(1).replace('.', ',') + 'k';
  return String(Math.round(n));
};
const fmtPct = (f) => (f == null || Number.isNaN(f) ? '—' : (f * 100).toFixed(1).replace('.', ',') + '%');
const fmtVol = (v) => {
  if (v == null || Number.isNaN(v)) return '—';
  if (v >= 1e6) return (v / 1e6).toFixed(2).replace('.', ',') + ' × 10⁶ µm³';
  if (v >= 1e3) return (v / 1e3).toFixed(1).replace('.', ',') + ' × 10³ µm³';
  return Math.round(v) + ' µm³';
};
const fmtEI = (ratio) => {
  if (ratio === null || ratio === undefined) return '∞ (100% Excitatório)';
  if (!Number.isFinite(ratio)) return '∞ (100% Excitatório)';
  return ratio.toFixed(2).replace('.', ',') + ' : 1';
};

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getDominantNT(region) {
  const fracs = region?.nt_fractions || {};
  let bestKey = 'unknown';
  let bestVal = -1;
  for (const key of NT_ORDER) {
    if (key === 'unknown') continue;
    const v = fracs[key] ?? 0;
    if (v > bestVal) {
      bestVal = v;
      bestKey = key;
    }
  }
  return bestVal > 0 ? bestKey : 'unknown';
}

function getActiveExperiment() {
  if (!state.experimentsData?.experiments?.length) return null;
  return state.experimentsData.experiments.find((e) => e.id === state.activeExperimentId)
    || state.experimentsData.experiments[0];
}

function getRegionActivity(exp, regionId) {
  const act = exp?.metrics?.region_activity?.[regionId];
  if (!act) return null;
  const norm = act.norm ?? act.normalized_activity ?? 0;
  return {
    mean_hz: act.mean_hz ?? 0,
    peak_hz: act.peak_hz ?? 0,
    active_frac: act.active_frac ?? 0,
    onset_ms: act.onset_ms ?? null,
    norm: Math.max(0, Math.min(1, norm)),
  };
}

function isPointClipped(x, y, z) {
  if (state.clip.x.enabled && x > state.clip.x.value) return true;
  if (state.clip.y.enabled && y > state.clip.y.value) return true;
  if (state.clip.z.enabled && z > state.clip.z.value) return true;
  return false;
}

// ============================================================================
// Three.js Initialization
// ============================================================================
function initThree() {
  const canvas = document.getElementById('three-canvas');
  const container = document.getElementById('viewport-container');

  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.localClippingEnabled = true;

  scene = new THREE.Scene();

  camera = new THREE.PerspectiveCamera(
    42,
    container.clientWidth / Math.max(1, container.clientHeight),
    1,
    16000
  );
  camera.position.set(0, 140, 960);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.95;
  controls.panSpeed = 0.75;
  controls.minDistance = 80;
  controls.maxDistance = 4200;
  controls.autoRotate = state.autoOrbit;
  controls.autoRotateSpeed = 0.75;

  // 3-Point Scientific Studio Lighting + Soft Hemisphere
  const hemi = new THREE.HemisphereLight(0xdbeafe, 0x0b1222, 0.9);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
  keyLight.position.set(420, 560, 620);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.68);
  fillLight.position.set(-540, 180, 320);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xfde68a, 0.55);
  rimLight.position.set(80, -320, -680);
  scene.add(rimLight);

  // Subtle Reference Grid (µm)
  referenceGrid = new THREE.GridHelper(1200, 24, 0x334155, 0x172033);
  referenceGrid.position.y = -215;
  referenceGrid.material.opacity = 0.26;
  referenceGrid.material.transparent = true;
  scene.add(referenceGrid);

  brainGroup = new THREE.Group();
  tractsGroup = new THREE.Group();
  tractsGroup.visible = state.showTracts;
  scene.add(brainGroup);
  scene.add(tractsGroup);

  window.addEventListener('resize', onWindowResize);
  setupViewportInteraction(canvas);
}

function onWindowResize() {
  const container = document.getElementById('viewport-container');
  const w = container.clientWidth;
  const h = Math.max(1, container.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  if (neuronsPoints?.material?.uniforms?.uPixelRatio) {
    neuronsPoints.material.uniforms.uPixelRatio.value = renderer.getPixelRatio();
  }
  if (pulsePoints?.material?.uniforms?.uPixelRatio) {
    pulsePoints.material.uniforms.uPixelRatio.value = renderer.getPixelRatio();
  }
}

// ============================================================================
// Data Loading (Multi-Atlas Index + Atlas Bundle)
// ============================================================================
function setLoading(visible, title = '', detail = '') {
  const overlay = document.getElementById('loading-overlay');
  if (title) document.getElementById('loading-title').textContent = title;
  if (detail) document.getElementById('loading-detail').textContent = detail;
  overlay.classList.toggle('fade-out', !visible);
}

async function fetchJsonSafe(url, optional = false) {
  try {
    const res = await fetch(url);
    if (!res.ok) {
      if (optional) return null;
      throw new Error(`HTTP ${res.status} ao carregar ${url}`);
    }
    return await res.json();
  } catch (err) {
    if (optional) return null;
    throw err;
  }
}

async function fetchBinarySafe(url, optional = false) {
  try {
    const res = await fetch(url);
    if (!res.ok) {
      if (optional) return null;
      throw new Error(`HTTP ${res.status} ao carregar ${url}`);
    }
    return await res.arrayBuffer();
  } catch (err) {
    if (optional) return null;
    throw err;
  }
}

async function loadAtlasIndex() {
  setLoading(true, 'Carregando Registro de Atlas...', 'Lendo data/atlases/index.json');
  const idx = await fetchJsonSafe('./data/atlases/index.json');
  state.atlasIndex = idx;

  // Apply URL display/color/orbit preferences before first load
  const qMode = state.urlParams.get('mode');
  if (qMode && VALID_DISPLAY_MODES.has(qMode)) {
    state.displayMode = qMode;
  }
  const qColor = state.urlParams.get('color');
  if (qColor && VALID_COLOR_MODES.has(qColor)) {
    state.colorMode = qColor;
  }
  if (state.urlParams.get('orbit') === '1') {
    setAutoOrbit(true);
  }
  syncDisplayModeButtons();
  syncColorModeButtons();

  const select = document.getElementById('atlas-select');
  select.innerHTML = '';
  const availableIds = new Set();
  for (const entry of idx.atlases || []) {
    availableIds.add(entry.atlas_id);
    const opt = document.createElement('option');
    opt.value = entry.atlas_id;
    let shortName;
    if (entry.atlas_id === 'flywire_v783') {
      shortName = `FlyWire v783 — Cérebro Fêmea (${fmtCompact(entry.neuron_count)})`;
    } else if (entry.atlas_id === 'male_cns_v1') {
      shortName = `Male CNS v1.0 — Cérebro + VNC (${fmtCompact(entry.neuron_count)})`;
    } else {
      shortName = `${entry.title_pt || entry.title_en} (${fmtCompact(entry.neuron_count)})`;
    }
    opt.textContent = shortName;
    select.appendChild(opt);
  }

  const qAtlas = state.urlParams.get('atlas');
  const initialId = (qAtlas && availableIds.has(qAtlas))
    ? qAtlas
    : (idx.default_atlas_id || idx.atlases?.[0]?.atlas_id);

  if (initialId) {
    select.value = initialId;
    await loadAtlas(initialId);
  } else {
    setLoading(true, 'Nenhum Atlas Encontrado', 'Verifique data/atlases/index.json');
  }
}

function disposeCurrentAtlas() {
  for (const entry of submeshEntries) {
    entry.mesh.geometry.dispose();
    entry.material.dispose();
    brainGroup.remove(entry.mesh);
  }
  submeshEntries = [];
  submeshByKey.clear();

  clearTractsScene();

  if (neuronsPoints) {
    neuronsPoints.geometry.dispose();
    neuronsPoints.material.dispose();
    scene.remove(neuronsPoints);
    neuronsPoints = null;
  }

  if (constellationLines) {
    constellationLines.geometry.dispose();
    constellationLines.material.dispose();
    scene.remove(constellationLines);
    constellationLines = null;
  }

  if (pulsePoints) {
    pulsePoints.geometry.dispose();
    pulsePoints.material.dispose();
    scene.remove(pulsePoints);
    pulsePoints = null;
  }
  pulseAgents = [];

  state.neuronsRaw = null;
  state.edgesRaw = null;
  state.selectedRegionId = null;
  state.hoveredRegionId = null;
  state.hiddenRegions.clear();
  state.sideFilter = 'all';
  state.activePreset = 'all';
}

async function loadAtlas(atlasId) {
  try {
    setLoading(true, `Carregando ${atlasId}...`, 'Baixando manifesto e índices anatômicos');
    disposeCurrentAtlas();

    const baseDir = `./data/atlases/${atlasId}`;
    const manifest = await fetchJsonSafe(`${baseDir}/manifest.json`);
    state.currentAtlasId = atlasId;
    state.manifest = manifest;

    // Populate lookup maps
    state.lobeById.clear();
    state.regionById.clear();
    state.regionIndexById.clear();
    for (const lobe of manifest.macro_lobes || []) {
      state.lobeById.set(lobe.id, lobe);
    }
    (manifest.regions || []).forEach((reg, idx) => {
      state.regionById.set(reg.id, reg);
      state.regionIndexById.set(reg.id, idx);
    });

    state.hasVnc = (manifest.macro_lobes || []).some((l) => l.id.startsWith('vnc_'));

    // Update badges
    document.getElementById('region-count-badge').textContent =
      `${manifest.macro_lobes.length} lobos • ${manifest.regions.length} regiões`;
    document.getElementById('atlas-scope-badge').textContent = state.hasVnc ? 'Cérebro + VNC' : 'Cérebro';

    // Brain center, dimensions & clipping bounds
    const bc = manifest.global_stats?.brain_center_um || [0, 0, 0];
    state.brainCenter.set(bc[0], bc[1], bc[2]);
    const dims = manifest.coordinate_system?.dimensions_um || [820, 400, 280];
    state.brainDims = dims;
    state.brainRadius = Math.max(dims[0], dims[1], dims[2]) * 0.56;
    controls.maxDistance = Math.max(3600, state.brainRadius * 6.2);
    configureClipSlidersFromManifest(manifest);

    // Build adaptive presets for this atlas
    renderAdaptivePresetsUI();

    // Load meshes, tracts, neurons, constellation edges, experiments in parallel
    setLoading(true, 'Construindo Constelação & Malhas 3D...', 'Carregando estrelas, filamentos sinápticos e volumes');
    const [
      meshesIndex,
      meshesBuffer,
      tractsData,
      neuronsMeta,
      neuronsBuffer,
      experimentsData,
    ] = await Promise.all([
      fetchJsonSafe(`${baseDir}/${manifest.files?.meshes_index || 'meshes_index.json'}`),
      fetchBinarySafe(`${baseDir}/${manifest.files?.meshes_bin || 'meshes.bin'}`),
      fetchJsonSafe(`${baseDir}/${manifest.files?.tracts || 'tracts.json'}`, true),
      fetchJsonSafe(`${baseDir}/${manifest.files?.neurons_sample_meta || 'neurons_sample_meta.json'}`, true),
      fetchBinarySafe(`${baseDir}/${manifest.files?.neurons_sample_bin || 'neurons_sample.bin'}`, true),
      fetchJsonSafe(`${baseDir}/experiments.json`, true),
    ]);

    // Load constellation edges binary if referenced in meta or manifest
    const edgesFile = neuronsMeta?.constellation_edges_file || manifest.files?.constellation_edges || 'constellation_edges.bin';
    const edgesBuffer = await fetchBinarySafe(`${baseDir}/${edgesFile}`, true);

    state.meshesIndex = meshesIndex;
    state.tractsData = tractsData;
    state.neuronsMeta = neuronsMeta;
    state.experimentsData = experimentsData || (manifest.experiments?.length ? { experiments: manifest.experiments } : null);

    // Build 3D objects
    buildVolumetricMeshes(meshesIndex, meshesBuffer);
    if (neuronsMeta && neuronsBuffer) {
      buildNeuronStarfield(neuronsMeta, neuronsBuffer);
    }
    if (neuronsMeta && edgesBuffer && state.neuronsRaw) {
      buildConstellationFilaments(neuronsMeta, edgesBuffer);
    }

    const starCount = state.neuronsRaw?.count || 0;
    const edgeCount = state.edgesRaw?.count || 0;
    const starK = Math.round(starCount / 1000) + 'k';
    const edgeK = Math.round(edgeCount / 1000) + 'k';
    document.getElementById('constellation-stats-badge').textContent =
      edgeCount > 0 ? `${starK} ★ • ${edgeK} fios` : `${starK} ★`;

    populateExperimentsUI();
    rebuildTractsGeometry();
    buildPulseSystem();

    // Update Grid size & position cleanly below ventral bound
    const minBounds = manifest.coordinate_system?.centered_bounds_min_um || [-410, -200, -140];
    const maxDim = Math.max(dims[0], dims[2], 900);
    const gridScale = Math.max(1.0, (maxDim * 1.45) / 1200);
    referenceGrid.scale.set(gridScale, 1, gridScale);
    referenceGrid.position.set(state.brainCenter.x, minBounds[1] - 28, state.brainCenter.z);

    // Apply URL preset on initial load if requested
    if (!state.urlApplied) {
      state.urlApplied = true;
      const qPreset = state.urlParams.get('preset');
      if (qPreset && DISSECTION_PRESETS[qPreset]) {
        applyDissectionPreset(qPreset);
      }
    }

    // Sync visuals & UI
    applyDisplayModeVisibility();
    applyColorsAndHighlight();
    applyVisibilityAndExplode();
    updateClippingPlanes();
    renderRegionTree();
    renderInspector();
    renderLegend();
    setCameraPreset('iso', false);

    setLoading(false);
  } catch (err) {
    console.error('Erro ao carregar atlas:', err);
    setLoading(true, 'Erro ao Carregar Atlas', err.message || String(err));
  }
}

function configureClipSlidersFromManifest(manifest) {
  const minB = manifest.coordinate_system?.centered_bounds_min_um || [-420, -220, -160];
  const maxB = manifest.coordinate_system?.centered_bounds_max_um || [420, 220, 160];
  const pad = 25;

  const setup = (axis, minV, maxV) => {
    const slider = document.getElementById(`clip-${axis}-slider`);
    const cb = document.getElementById(`clip-${axis}-enable`);
    const valEl = document.getElementById(`clip-${axis}-val`);
    slider.min = Math.floor(minV - pad);
    slider.max = Math.ceil(maxV + pad);
    slider.value = Math.ceil(maxV + pad);
    slider.disabled = true;
    cb.checked = false;
    valEl.textContent = 'OFF';
    state.clip[axis].enabled = false;
    state.clip[axis].value = Number(slider.value);
  };

  setup('x', minB[0], maxB[0]);
  setup('y', minB[1], maxB[1]);
  setup('z', minB[2], maxB[2]);
  updateClippingPlanes();
}

// ============================================================================
// 3D Volumetric Meshes Builder
// ============================================================================
function buildVolumetricMeshes(meshesIndex, buffer) {
  if (!meshesIndex || !buffer) return;

  for (const sm of meshesIndex.submeshes || []) {
    const posArray = new Float32Array(buffer, sm.positions_byte_offset, sm.vertex_count * 3);
    const normArray = new Float32Array(buffer, sm.normals_byte_offset, sm.vertex_count * 3);
    const idxArray = new Uint32Array(buffer, sm.indices_byte_offset, sm.triangle_count * 3);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(normArray, 3));
    geom.setIndex(new THREE.BufferAttribute(idxArray, 1));
    geom.computeBoundingSphere();

    const baseColor = new THREE.Color(sm.color_hex || '#38BDF8');
    const mat = new THREE.MeshPhysicalMaterial({
      color: baseColor,
      emissive: new THREE.Color(0x000000),
      emissiveIntensity: 0.0,
      roughness: 0.36,
      metalness: 0.05,
      clearcoat: 0.35,
      clearcoatRoughness: 0.25,
      reflectivity: 0.5,
      transparent: true,
      opacity: 0.06,
      depthWrite: false,
      side: THREE.FrontSide,
      clippingPlanes: [],
      clipShadows: false,
    });

    const mesh = new THREE.Mesh(geom, mat);
    mesh.userData = {
      submeshId: sm.id,
      regionId: sm.region_id,
      macroLobeId: sm.macro_lobe_id,
      side: sm.side || 'center',
    };
    brainGroup.add(mesh);

    const dir = sm.explode_dir || [0, 1, 0];
    const entry = {
      meta: sm,
      mesh,
      material: mat,
      basePos: new THREE.Vector3(0, 0, 0),
      explodeDir: new THREE.Vector3(dir[0], dir[1], dir[2]),
    };
    submeshEntries.push(entry);
    submeshByKey.set(`${sm.region_id}__${sm.side || 'center'}`, entry);
  }
}

// ============================================================================
// 3D Neural Constellation Starfield (Custom GLSL ShaderMaterial)
// ============================================================================
function buildNeuronStarfield(meta, buffer) {
  const count = meta.neuron_count;
  const basePositions = new Float32Array(buffer, meta.positions_byte_offset, count * 3);
  const regionIdx = new Uint8Array(buffer, meta.region_idx_byte_offset, count);
  const ntIdx = new Uint8Array(buffer, meta.nt_idx_byte_offset, count);
  const sideIdx = new Uint8Array(buffer, meta.side_idx_byte_offset, count);

  let degree;
  if (
    meta.degree_byte_offset != null &&
    meta.degree_byte_offset + count <= buffer.byteLength
  ) {
    degree = new Uint8Array(buffer, meta.degree_byte_offset, count);
  } else {
    degree = new Uint8Array(count);
    degree.fill(128);
  }

  const dynPositions = new Float32Array(basePositions);
  const colors = new Float32Array(count * 3);
  const degNorm = new Float32Array(count);
  const seeds = new Float32Array(count);
  const alphas = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    degNorm[i] = degree[i] / 255.0;
    // Deterministic hash for per-star organic shimmer phase
    seeds[i] = ((i * 2654435761) >>> 0) / 4294967295.0;
    alphas[i] = 1.0;
  }

  state.neuronsRaw = { basePositions, dynPositions, regionIdx, ntIdx, sideIdx, degree, count };

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(dynPositions, 3));
  geom.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geom.setAttribute('aDegree', new THREE.BufferAttribute(degNorm, 1));
  geom.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geom.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

  const mat = new THREE.ShaderMaterial({
    vertexShader: STAR_VERTEX_SHADER,
    fragmentShader: STAR_FRAGMENT_SHADER,
    uniforms: {
      uTime: { value: 0 },
      uStarScale: { value: state.starScale },
      uPixelRatio: { value: renderer.getPixelRatio() },
      uModeDim: { value: 1.0 },
      uClipEnabled: { value: new THREE.Vector3(0, 0, 0) },
      uClipValues: { value: new THREE.Vector3(9999, 9999, 9999) },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  neuronsPoints = new THREE.Points(geom, mat);
  neuronsPoints.frustumCulled = false;
  neuronsPoints.renderOrder = 4;
  scene.add(neuronsPoints);

  updateNeuronColors();
}

function updateNeuronColors() {
  if (!neuronsPoints || !state.neuronsRaw || !state.neuronsMeta) return;
  const { regionIdx, ntIdx, count } = state.neuronsRaw;
  const meta = state.neuronsMeta;
  const colorAttr = neuronsPoints.geometry.getAttribute('aColor');
  const arr = colorAttr.array;

  const regionCols = (meta.region_colors || []).map((hex) => new THREE.Color(hex));
  const ntCols = (meta.nt_colors || []).map((hex) => new THREE.Color(hex));
  const exp = state.colorMode === 'experiment' ? getActiveExperiment() : null;
  const expCols = exp
    ? (meta.region_ids || []).map((rid) => {
        const act = getRegionActivity(exp, rid);
        return sampleInferno(act ? act.norm : 0);
      })
    : null;

  for (let i = 0; i < count; i++) {
    let c;
    if (expCols) {
      c = expCols[regionIdx[i]] || regionCols[0];
    } else if (state.colorMode === 'nt') {
      c = ntCols[ntIdx[i]] || ntCols[0];
    } else {
      c = regionCols[regionIdx[i]] || regionCols[0];
    }
    arr[i * 3] = c.r;
    arr[i * 3 + 1] = c.g;
    arr[i * 3 + 2] = c.b;
  }
  colorAttr.needsUpdate = true;

  // Keep filament colors synced with exact neuron colors
  updateFilamentColors();
}

function updateNeuronPositionsAndAlphas() {
  if (!neuronsPoints || !state.neuronsRaw || !state.neuronsMeta) return;
  const { basePositions, dynPositions, regionIdx, sideIdx, count } = state.neuronsRaw;
  const regionIds = state.neuronsMeta.region_ids || [];
  const sideNames = state.neuronsMeta.side_names || ['left', 'right', 'center'];
  const posAttr = neuronsPoints.geometry.getAttribute('position');
  const alphaAttr = neuronsPoints.geometry.getAttribute('aAlpha');
  const aArr = alphaAttr.array;

  const explodeDist = state.explode * 240;
  const selId = state.selectedRegionId;
  const hovId = state.hoveredRegionId;

  const nReg = regionIds.length;
  const nSide = sideNames.length;
  const visTable = new Uint8Array(nReg * nSide);
  const alphaTable = new Float32Array(nReg * nSide);
  const dxTable = new Float32Array(nReg * nSide);
  const dyTable = new Float32Array(nReg * nSide);
  const dzTable = new Float32Array(nReg * nSide);

  for (let r = 0; r < nReg; r++) {
    const rid = regionIds[r];
    const regHidden = state.hiddenRegions.has(rid);
    const regObj = state.regionById.get(rid);
    const fallbackDir = regObj?.extra?.explode_dir || [0, 0, 0];

    let regAlpha = 1.0;
    if (selId) {
      regAlpha = rid === selId ? 1.48 : (rid === hovId ? 1.15 : 0.18);
    } else if (hovId) {
      regAlpha = rid === hovId ? 1.38 : 0.62;
    }

    for (let s = 0; s < nSide; s++) {
      const sName = sideNames[s];
      const idx = r * nSide + s;
      const sideOk = state.sideFilter === 'all' || sName === state.sideFilter || sName === 'center';
      const vis = (!regHidden && sideOk) ? 1 : 0;
      visTable[idx] = vis;
      alphaTable[idx] = vis ? regAlpha : 0.0;

      const smEntry = submeshByKey.get(`${rid}__${sName}`);
      const dir = smEntry ? smEntry.explodeDir : { x: fallbackDir[0], y: fallbackDir[1], z: fallbackDir[2] };
      dxTable[idx] = dir.x * explodeDist;
      dyTable[idx] = dir.y * explodeDist;
      dzTable[idx] = dir.z * explodeDist;
    }
  }

  for (let i = 0; i < count; i++) {
    const key = regionIdx[i] * nSide + sideIdx[i];
    aArr[i] = alphaTable[key];
    dynPositions[i * 3]     = basePositions[i * 3]     + dxTable[key];
    dynPositions[i * 3 + 1] = basePositions[i * 3 + 1] + dyTable[key];
    dynPositions[i * 3 + 2] = basePositions[i * 3 + 2] + dzTable[key];
  }

  posAttr.needsUpdate = true;
  alphaAttr.needsUpdate = true;

  // Sync constellation filaments with updated star positions, visibility & highlights
  updateFilamentPositionsAndAlphas();
}

// ============================================================================
// 3D Luminous Synaptic Filaments (constellation_edges.bin)
// ============================================================================
function buildConstellationFilaments(meta, buffer) {
  const stride = meta.constellation_edge_stride_bytes || 6;
  const maxEdges = Math.floor(buffer.byteLength / stride);
  const count = Math.min(meta.constellation_edge_count || maxEdges, maxEdges);
  if (count <= 0 || !state.neuronsRaw) return;

  const dv = new DataView(buffer);
  const neuronCount = state.neuronsRaw.count;

  // Parse and sort by weight_norm descending so density slider draws strongest edges first
  const order = new Uint32Array(count);
  const rawSrc = new Uint16Array(count);
  const rawDst = new Uint16Array(count);
  const rawW = new Uint8Array(count);
  const rawPol = new Uint8Array(count);

  for (let i = 0; i < count; i++) {
    const off = i * stride;
    rawSrc[i] = Math.min(neuronCount - 1, dv.getUint16(off, true));
    rawDst[i] = Math.min(neuronCount - 1, dv.getUint16(off + 2, true));
    rawW[i] = dv.getUint8(off + 4);
    rawPol[i] = dv.getUint8(off + 5);
    order[i] = i;
  }

  order.sort((a, b) => rawW[b] - rawW[a]);

  const srcIdx = new Uint16Array(count);
  const dstIdx = new Uint16Array(count);
  const weightNorm = new Uint8Array(count);
  const polarity = new Uint8Array(count);

  for (let i = 0; i < count; i++) {
    const idx = order[i];
    srcIdx[i] = rawSrc[idx];
    dstIdx[i] = rawDst[idx];
    weightNorm[i] = rawW[idx];
    polarity[i] = rawPol[idx];
  }

  state.edgesRaw = { srcIdx, dstIdx, weightNorm, polarity, count };

  const positions = new Float32Array(count * 6);
  const colors = new Float32Array(count * 6);
  const weights = new Float32Array(count * 2);
  const alphas = new Float32Array(count * 2);

  for (let i = 0; i < count; i++) {
    const w = weightNorm[i] / 255.0;
    weights[i * 2] = w;
    weights[i * 2 + 1] = w;
    alphas[i * 2] = 1.0;
    alphas[i * 2 + 1] = 1.0;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geom.setAttribute('aWeight', new THREE.BufferAttribute(weights, 1));
  geom.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

  const mat = new THREE.ShaderMaterial({
    vertexShader: FILAMENT_VERTEX_SHADER,
    fragmentShader: FILAMENT_FRAGMENT_SHADER,
    uniforms: {
      uFilamentGlow: { value: state.filamentGlow },
      uModeDim: { value: 1.0 },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  constellationLines = new THREE.LineSegments(geom, mat);
  constellationLines.frustumCulled = false;
  constellationLines.renderOrder = 3;
  scene.add(constellationLines);

  updateFilamentDrawRange();
  updateFilamentColors();
  updateFilamentPositionsAndAlphas();
}

function updateFilamentDrawRange() {
  if (!constellationLines || !state.edgesRaw) return;
  const total = state.edgesRaw.count;
  // When a region is selected, scan all edges so selected region's connections always shine
  const frac = state.selectedRegionId ? 1.0 : Math.max(0, Math.min(1, state.filamentGlow));
  const activeEdges = Math.round(total * frac);
  constellationLines.geometry.setDrawRange(0, activeEdges * 2);
  if (constellationLines.material.uniforms.uFilamentGlow) {
    // Smooth perceptual glow curve
    const glowVal = state.filamentGlow <= 0.001 ? 0.0 : (0.35 + state.filamentGlow * 0.95);
    constellationLines.material.uniforms.uFilamentGlow.value = glowVal;
  }
}

function updateFilamentColors() {
  if (!constellationLines || !state.edgesRaw || !neuronsPoints) return;
  const { srcIdx, dstIdx, count } = state.edgesRaw;
  const starCols = neuronsPoints.geometry.getAttribute('aColor').array;
  const colAttr = constellationLines.geometry.getAttribute('aColor');
  const out = colAttr.array;

  for (let i = 0; i < count; i++) {
    const s3 = srcIdx[i] * 3;
    const d3 = dstIdx[i] * 3;
    const o6 = i * 6;
    out[o6]     = starCols[s3];
    out[o6 + 1] = starCols[s3 + 1];
    out[o6 + 2] = starCols[s3 + 2];
    out[o6 + 3] = starCols[d3];
    out[o6 + 4] = starCols[d3 + 1];
    out[o6 + 5] = starCols[d3 + 2];
  }
  colAttr.needsUpdate = true;
}

function updateFilamentPositionsAndAlphas() {
  if (!constellationLines || !state.edgesRaw || !state.neuronsRaw || !state.neuronsMeta) return;
  const { srcIdx, dstIdx, count } = state.edgesRaw;
  const { dynPositions, regionIdx } = state.neuronsRaw;
  const starAlphas = neuronsPoints.geometry.getAttribute('aAlpha').array;
  const regionIds = state.neuronsMeta.region_ids || [];

  const posAttr = constellationLines.geometry.getAttribute('position');
  const pOut = posAttr.array;
  const alphaAttr = constellationLines.geometry.getAttribute('aAlpha');
  const aOut = alphaAttr.array;

  const selIdx = state.selectedRegionId ? regionIds.indexOf(state.selectedRegionId) : -1;
  const hovIdx = state.hoveredRegionId ? regionIds.indexOf(state.hoveredRegionId) : -1;
  const anyClip = state.clip.x.enabled || state.clip.y.enabled || state.clip.z.enabled;

  for (let i = 0; i < count; i++) {
    const s = srcIdx[i];
    const d = dstIdx[i];
    const s3 = s * 3;
    const d3 = d * 3;
    const sx = dynPositions[s3], sy = dynPositions[s3 + 1], sz = dynPositions[s3 + 2];
    const dx = dynPositions[d3], dy = dynPositions[d3 + 1], dz = dynPositions[d3 + 2];

    const o6 = i * 6;
    pOut[o6]     = sx;
    pOut[o6 + 1] = sy;
    pOut[o6 + 2] = sz;
    pOut[o6 + 3] = dx;
    pOut[o6 + 4] = dy;
    pOut[o6 + 5] = dz;

    let alpha = 1.0;
    if (starAlphas[s] <= 0.001 || starAlphas[d] <= 0.001) {
      alpha = 0.0;
    } else if (anyClip && (isPointClipped(sx, sy, sz) || isPointClipped(dx, dy, dz))) {
      alpha = 0.0;
    } else if (selIdx >= 0) {
      const touchesSel = regionIdx[s] === selIdx || regionIdx[d] === selIdx;
      alpha = touchesSel ? 2.55 : 0.05;
    } else if (hovIdx >= 0) {
      const touchesHov = regionIdx[s] === hovIdx || regionIdx[d] === hovIdx;
      alpha = touchesHov ? 1.95 : 0.42;
    }

    aOut[i * 2] = alpha;
    aOut[i * 2 + 1] = alpha;
  }

  posAttr.needsUpdate = true;
  alphaAttr.needsUpdate = true;
  updateFilamentDrawRange();
}

// ============================================================================
// 3D Synaptic Tracts Builder (TubeGeometry)
// ============================================================================
function clearTractsScene() {
  for (const item of tractEntries) {
    for (const m of item.meshes) {
      m.geometry.dispose();
      m.material.dispose();
      tractsGroup.remove(m);
    }
  }
  tractEntries = [];
}

function rebuildTractsGeometry() {
  clearTractsScene();
  if (!state.tractsData?.tracts?.length) return;

  const allTracts = state.tractsData.tracts;
  let filtered;
  if (state.selectedRegionId) {
    filtered = allTracts.filter(
      (t) => t.source_region_id === state.selectedRegionId || t.target_region_id === state.selectedRegionId
    );
  } else {
    filtered = allTracts.slice(0, state.topNTracts);
  }

  const activePlanes = getActiveClippingPlanes();
  const maxSyn = Math.max(1, allTracts[0]?.synapse_count || 1);

  for (const tract of filtered) {
    const rawCurves = tract.curves?.length ? tract.curves : (tract.control_points ? [tract.control_points] : []);
    const isExc = tract.polarity !== 'inhibitory';
    const colorHex = isExc ? 0x22d3ee : 0xfb7185;
    const weightNorm = Math.log10(1 + tract.synapse_count) / Math.log10(1 + maxSyn);
    const radius = 0.75 + weightNorm * 2.4;

    const meshes = [];
    const builtCurves = [];
    for (const pts of rawCurves) {
      if (!pts || pts.length < 2) continue;
      const vecs = pts.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const curve = new THREE.CatmullRomCurve3(vecs);
      builtCurves.push(curve);
      const geom = new THREE.TubeGeometry(curve, 22, radius, 7, false);
      const mat = new THREE.MeshStandardMaterial({
        color: colorHex,
        emissive: colorHex,
        emissiveIntensity: 0.7,
        roughness: 0.3,
        metalness: 0.1,
        transparent: true,
        opacity: state.selectedRegionId ? 0.92 : 0.72,
        clippingPlanes: activePlanes,
      });
      const mesh = new THREE.Mesh(geom, mat);
      tractsGroup.add(mesh);
      meshes.push(mesh);
    }
    tractEntries.push({ tract, curves: builtCurves, meshes });
  }
  applyDisplayModeVisibility();
}

// ============================================================================
// Animated Action-Potential Pulse System (Mode: 'pulse')
// ============================================================================
function buildPulseSystem() {
  if (pulsePoints) {
    pulsePoints.geometry.dispose();
    pulsePoints.material.dispose();
    scene.remove(pulsePoints);
    pulsePoints = null;
  }
  pulseAgents = [];

  // 1. Create pulses along 3D Bezier curves from tracts.json
  const allTracts = state.tractsData?.tracts || [];
  const maxTractsForPulses = Math.min(allTracts.length, 85);
  for (let i = 0; i < maxTractsForPulses; i++) {
    const tract = allTracts[i];
    const rawCurves = tract.curves?.length ? tract.curves : (tract.control_points ? [tract.control_points] : []);
    if (!rawCurves.length || rawCurves[0].length < 2) continue;
    const vecs = rawCurves[0].map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const curve = new THREE.CatmullRomCurve3(vecs);
    const isExc = tract.polarity !== 'inhibitory';
    const baseCol = new THREE.Color(isExc ? '#38BDF8' : '#FB7185');
    const pulsesPerTract = i < 25 ? 4 : 2;
    for (let k = 0; k < pulsesPerTract; k++) {
      pulseAgents.push({
        kind: 'tract',
        curve,
        srcRegionId: tract.source_region_id,
        dstRegionId: tract.target_region_id,
        phase: (k / pulsesPerTract + (i * 0.137)) % 1.0,
        baseSpeed: 0.24 + (i % 7) * 0.032,
        polarity: isExc ? 1 : 0,
        baseColor: baseCol,
      });
    }
  }

  // 2. Create pulses along top strong constellation edges
  if (state.edgesRaw && state.neuronsMeta) {
    const { srcIdx, dstIdx, polarity, count } = state.edgesRaw;
    const { regionIdx } = state.neuronsRaw;
    const regionIds = state.neuronsMeta.region_ids || [];
    const regionCols = state.neuronsMeta.region_colors || [];
    const nEdgePulses = Math.min(count, 420);
    for (let i = 0; i < nEdgePulses; i++) {
      const sReg = regionIdx[srcIdx[i]];
      const dReg = regionIdx[dstIdx[i]];
      const colHex = regionCols[sReg] || '#38BDF8';
      pulseAgents.push({
        kind: 'edge',
        edgeIndex: i,
        srcRegionId: regionIds[sReg] || '',
        dstRegionId: regionIds[dReg] || '',
        phase: ((i * 0.6180339) % 1.0),
        baseSpeed: 0.32 + (i % 9) * 0.038,
        polarity: polarity[i],
        baseColor: new THREE.Color(colHex),
      });
    }
  }

  const total = pulseAgents.length;
  if (total === 0) return;

  const positions = new Float32Array(total * 3);
  const colors = new Float32Array(total * 3);
  const sizes = new Float32Array(total);
  const alphas = new Float32Array(total);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
  geom.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
  geom.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));

  const mat = new THREE.ShaderMaterial({
    vertexShader: PULSE_VERTEX_SHADER,
    fragmentShader: PULSE_FRAGMENT_SHADER,
    uniforms: {
      uPixelRatio: { value: renderer.getPixelRatio() },
      uClipEnabled: { value: new THREE.Vector3(0, 0, 0) },
      uClipValues: { value: new THREE.Vector3(9999, 9999, 9999) },
    },
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });

  pulsePoints = new THREE.Points(geom, mat);
  pulsePoints.frustumCulled = false;
  pulsePoints.renderOrder = 5;
  pulsePoints.visible = state.displayMode === 'pulse';
  scene.add(pulsePoints);
}

function updatePulsesAnimation(dt, elapsedSec) {
  if (!pulsePoints || !pulsePoints.visible || !pulseAgents.length) return;
  const posAttr = pulsePoints.geometry.getAttribute('position');
  const colAttr = pulsePoints.geometry.getAttribute('aColor');
  const sizeAttr = pulsePoints.geometry.getAttribute('aSize');
  const alphaAttr = pulsePoints.geometry.getAttribute('aAlpha');

  const pArr = posAttr.array;
  const cArr = colAttr.array;
  const sArr = sizeAttr.array;
  const aArr = alphaAttr.array;

  const exp = state.colorMode === 'experiment' ? getActiveExperiment() : null;
  const selId = state.selectedRegionId;
  const dynPos = state.neuronsRaw?.dynPositions;
  const starAlphas = neuronsPoints?.geometry?.getAttribute('aAlpha')?.array;
  const edgesRaw = state.edgesRaw;

  // In experiment mode, compute wave cycle (0..1 over 3.6 seconds) synced to onset_ms
  const waveCycleMs = 260; // typical propagation window in ms
  const cyclePosMs = ((elapsedSec * 75) % (waveCycleMs + 80));

  for (let i = 0; i < pulseAgents.length; i++) {
    const ag = pulseAgents[i];
    let visible = !state.hiddenRegions.has(ag.srcRegionId) && !state.hiddenRegions.has(ag.dstRegionId);
    let speedMult = 1.0;
    let alpha = 0.95;
    let size = ag.kind === 'tract' ? 14.5 : 10.5;
    _tmpCol.copy(ag.baseColor);

    if (selId) {
      const touches = ag.srcRegionId === selId || ag.dstRegionId === selId;
      if (touches) {
        alpha = 1.25;
        size *= 1.28;
      } else {
        alpha = 0.08;
        size *= 0.7;
      }
    }

    if (exp) {
      const actSrc = getRegionActivity(exp, ag.srcRegionId);
      const actDst = getRegionActivity(exp, ag.dstRegionId);
      const norm = Math.max(actSrc?.norm ?? 0, actDst?.norm ?? 0);
      const onset = actSrc?.onset_ms ?? actDst?.onset_ms ?? 0;

      speedMult = 0.35 + norm * 2.1;
      const waveGate = cyclePosMs >= onset ? Math.min(1.0, (cyclePosMs - onset) / 25.0) : 0.12;
      alpha *= (0.12 + norm * 1.15) * waveGate;
      size *= (0.75 + norm * 0.85);
      _tmpCol.copy(sampleInferno(Math.max(0.18, norm)));
    }

    ag.phase = (ag.phase + dt * ag.baseSpeed * speedMult) % 1.0;
    const t = ag.phase;

    if (ag.kind === 'tract' && ag.curve) {
      ag.curve.getPoint(t, _tmpVec);
      pArr[i * 3]     = _tmpVec.x;
      pArr[i * 3 + 1] = _tmpVec.y;
      pArr[i * 3 + 2] = _tmpVec.z;
    } else if (ag.kind === 'edge' && edgesRaw && dynPos) {
      const s = edgesRaw.srcIdx[ag.edgeIndex];
      const d = edgesRaw.dstIdx[ag.edgeIndex];
      if (starAlphas && (starAlphas[s] <= 0.001 || starAlphas[d] <= 0.001)) {
        visible = false;
      } else {
        const s3 = s * 3;
        const d3 = d * 3;
        pArr[i * 3]     = dynPos[s3]     + (dynPos[d3]     - dynPos[s3])     * t;
        pArr[i * 3 + 1] = dynPos[s3 + 1] + (dynPos[d3 + 1] - dynPos[s3 + 1]) * t;
        pArr[i * 3 + 2] = dynPos[s3 + 2] + (dynPos[d3 + 2] - dynPos[s3 + 2]) * t;
      }
    } else {
      visible = false;
    }

    // Smooth fade-in and fade-out at path endpoints
    const endFade = Math.sin(t * Math.PI);
    aArr[i] = visible ? alpha * endFade : 0.0;
    sArr[i] = size;
    cArr[i * 3]     = _tmpCol.r;
    cArr[i * 3 + 1] = _tmpCol.g;
    cArr[i * 3 + 2] = _tmpCol.b;
  }

  posAttr.needsUpdate = true;
  colAttr.needsUpdate = true;
  sizeAttr.needsUpdate = true;
  alphaAttr.needsUpdate = true;
}

// ============================================================================
// Display Mode, Coloring, Highlight, Visibility, Explode & Clipping
// ============================================================================
function applyDisplayModeVisibility() {
  const mode = state.displayMode;

  if (neuronsPoints) {
    const showStars = mode === 'constellation' || mode === 'hybrid' || mode === 'pulse' || mode === 'wireframe';
    neuronsPoints.visible = showStars;
    const dim =
      mode === 'constellation' ? 1.0 :
      mode === 'hybrid'        ? 0.94 :
      mode === 'pulse'         ? 0.80 :
      mode === 'wireframe'     ? 0.44 : 0.0;
    neuronsPoints.material.uniforms.uModeDim.value = dim;
  }

  if (constellationLines) {
    const showFilaments = mode === 'constellation' || mode === 'hybrid' || mode === 'wireframe' || mode === 'pulse';
    constellationLines.visible = showFilaments;
    const fDim =
      mode === 'constellation' ? 1.0 :
      mode === 'hybrid'        ? 0.72 :
      mode === 'wireframe'     ? 0.78 :
      mode === 'pulse'         ? 0.68 : 0.0;
    constellationLines.material.uniforms.uModeDim.value = fDim;
  }

  if (pulsePoints) {
    pulsePoints.visible = mode === 'pulse';
  }

  // Tracts tubes are shown when user toggles Tratos 3D, or subtly in wireframe if enabled
  tractsGroup.visible = state.showTracts;
}

function getActiveClippingPlanes() {
  const planes = [];
  if (state.clip.x.enabled) planes.push(clipPlaneX);
  if (state.clip.y.enabled) planes.push(clipPlaneY);
  if (state.clip.z.enabled) planes.push(clipPlaneZ);
  return planes;
}

function updateClippingPlanes() {
  clipPlaneX.constant = state.clip.x.value;
  clipPlaneY.constant = state.clip.y.value;
  clipPlaneZ.constant = state.clip.z.value;

  const activePlanes = getActiveClippingPlanes();
  const hasClip = activePlanes.length > 0;

  for (const entry of submeshEntries) {
    entry.material.clippingPlanes = activePlanes;
    entry.material.side = hasClip ? THREE.DoubleSide : THREE.FrontSide;
    entry.material.needsUpdate = true;
  }
  for (const item of tractEntries) {
    for (const m of item.meshes) {
      m.material.clippingPlanes = activePlanes;
    }
  }

  const clipEn = new THREE.Vector3(
    state.clip.x.enabled ? 1 : 0,
    state.clip.y.enabled ? 1 : 0,
    state.clip.z.enabled ? 1 : 0
  );
  const clipVals = new THREE.Vector3(
    state.clip.x.value,
    state.clip.y.value,
    state.clip.z.value
  );

  if (neuronsPoints?.material?.uniforms) {
    neuronsPoints.material.uniforms.uClipEnabled.value.copy(clipEn);
    neuronsPoints.material.uniforms.uClipValues.value.copy(clipVals);
  }
  if (pulsePoints?.material?.uniforms) {
    pulsePoints.material.uniforms.uClipEnabled.value.copy(clipEn);
    pulsePoints.material.uniforms.uClipValues.value.copy(clipVals);
  }

  // Sync filament endpoint clipping
  updateFilamentPositionsAndAlphas();
}

function getRegionDisplayColor(regionId) {
  const region = state.regionById.get(regionId);
  if (!region) return new THREE.Color('#64748B');

  if (state.colorMode === 'nt') {
    const dom = getDominantNT(region);
    return new THREE.Color(NT_META[dom]?.color || '#64748B');
  }
  if (state.colorMode === 'experiment') {
    const exp = getActiveExperiment();
    if (!exp) return new THREE.Color('#334155');
    const act = getRegionActivity(exp, regionId);
    return sampleInferno(act ? act.norm : 0);
  }
  return new THREE.Color(region.color_hex || '#38BDF8');
}

function applyColorsAndHighlight() {
  const selId = state.selectedRegionId;
  const hovId = state.hoveredRegionId;
  const exp = state.colorMode === 'experiment' ? getActiveExperiment() : null;
  const mode = state.displayMode;

  for (const entry of submeshEntries) {
    const rid = entry.meta.region_id;
    const mat = entry.material;
    const baseColor = getRegionDisplayColor(rid);
    mat.color.copy(baseColor);

    const isSelected = rid === selId;
    const isHovered = rid === hovId;

    mat.wireframe = mode === 'wireframe';

    if (mode === 'constellation' || mode === 'pulse') {
      // Ultra-subtle ghost halo shell (or invisible but raycastable when halo OFF)
      if (isSelected) {
        mat.colorWrite = true;
        mat.opacity = 0.16;
        mat.transparent = true;
        mat.depthWrite = false;
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = 0.45;
      } else if (isHovered) {
        mat.colorWrite = true;
        mat.opacity = 0.11;
        mat.transparent = true;
        mat.depthWrite = false;
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = 0.3;
      } else if (state.showHalo) {
        mat.colorWrite = true;
        mat.opacity = selId ? 0.025 : 0.055;
        mat.transparent = true;
        mat.depthWrite = false;
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = 0.12;
      } else {
        // 100% invisible visually while mesh.visible stays true for instant raycast hover/click!
        mat.colorWrite = false;
        mat.opacity = 0.0;
        mat.transparent = true;
        mat.depthWrite = false;
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0.0;
      }
      mat.roughness = 0.25;
      mat.clearcoat = 0.4;
    } else if (mode === 'hybrid') {
      // Translucent glass volumetric lobes wrapping the glowing galaxy
      mat.colorWrite = true;
      let targetOpacity = Math.max(0.08, state.opacity * 0.26);
      if (selId && !isSelected) targetOpacity *= 0.35;
      if (isSelected) targetOpacity = Math.min(0.62, Math.max(0.42, state.opacity * 0.55));
      else if (isHovered) targetOpacity = Math.min(0.48, targetOpacity * 1.65);

      mat.opacity = targetOpacity;
      mat.transparent = true;
      mat.depthWrite = false;
      mat.roughness = 0.16;
      mat.clearcoat = 0.72;
      mat.emissive.copy(baseColor);
      mat.emissiveIntensity = isSelected ? 0.42 : (isHovered ? 0.28 : 0.12);
    } else if (mode === 'wireframe') {
      mat.colorWrite = true;
      let targetOpacity = Math.max(0.16, state.opacity * 0.34);
      if (selId && !isSelected) targetOpacity *= 0.28;
      if (isSelected) targetOpacity = 0.78;
      else if (isHovered) targetOpacity = 0.56;

      mat.opacity = targetOpacity;
      mat.transparent = true;
      mat.depthWrite = false;
      mat.emissive.copy(baseColor);
      mat.emissiveIntensity = isSelected ? 0.65 : (isHovered ? 0.42 : 0.26);
    } else {
      // 'volumetric' — classic solid anatomical studio lobes
      mat.colorWrite = true;
      let targetOpacity = state.opacity;
      if (selId && !isSelected) {
        targetOpacity = Math.min(state.opacity, Math.max(0.18, state.opacity * 0.42));
      }
      if (isSelected) {
        targetOpacity = Math.min(1.0, Math.max(0.95, state.opacity));
      }

      mat.opacity = targetOpacity;
      mat.transparent = targetOpacity < 0.99;
      mat.depthWrite = targetOpacity >= 0.85;
      mat.roughness = 0.36;
      mat.clearcoat = 0.35;

      if (isSelected) {
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = 0.45;
      } else if (isHovered) {
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = 0.28;
      } else if (exp) {
        const act = getRegionActivity(exp, rid);
        const norm = act ? act.norm : 0;
        mat.emissive.copy(baseColor);
        mat.emissiveIntensity = norm * 0.42;
      } else {
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0.0;
      }
    }
  }

  updateNeuronColors();
  updateNeuronPositionsAndAlphas();
}

function applyVisibilityAndExplode() {
  const explodeDist = state.explode * 240;

  for (const entry of submeshEntries) {
    const rid = entry.meta.region_id;
    const side = entry.meta.side || 'center';
    const regVisible = !state.hiddenRegions.has(rid);
    const sideVisible = state.sideFilter === 'all' || side === state.sideFilter || side === 'center';
    entry.mesh.visible = regVisible && sideVisible;

    entry.mesh.position.set(
      entry.basePos.x + entry.explodeDir.x * explodeDist,
      entry.basePos.y + entry.explodeDir.y * explodeDist,
      entry.basePos.z + entry.explodeDir.z * explodeDist
    );
  }

  updateNeuronPositionsAndAlphas();
}

// ============================================================================
// Camera Presets & Smooth Focus
// ============================================================================
function animateCameraTo(targetPos, targetLookAt, animate = true) {
  if (!animate) {
    camera.position.copy(targetPos);
    controls.target.copy(targetLookAt);
    controls.update();
    camAnim.active = false;
    return;
  }
  camAnim.startPos.copy(camera.position);
  camAnim.endPos.copy(targetPos);
  camAnim.startTarget.copy(controls.target);
  camAnim.endTarget.copy(targetLookAt);
  camAnim.t = 0;
  camAnim.active = true;
}

function setCameraPreset(preset, animate = true) {
  const c = state.brainCenter;
  // Adaptive distance for Brain (~815 µm) vs Whole CNS (~941 µm tall)
  const heightSpan = state.brainDims?.[1] || 400;
  const widthSpan = state.brainDims?.[0] || 820;
  const d = state.hasVnc
    ? Math.max(1220, heightSpan * 1.48)
    : Math.max(780, Math.max(widthSpan, heightSpan) * 1.18);

  let offset;
  switch (preset) {
    case 'anterior':  offset = new THREE.Vector3(0, 0, d); break;
    case 'posterior': offset = new THREE.Vector3(0, 0, -d); break;
    case 'dorsal':    offset = new THREE.Vector3(0, d, 0.01); break;
    case 'ventral':   offset = new THREE.Vector3(0, -d, 0.01); break;
    case 'left':      offset = new THREE.Vector3(-d, 0, 0); break;
    case 'right':     offset = new THREE.Vector3(d, 0, 0); break;
    case 'iso':
    case 'reset':
    default:
      offset = state.hasVnc
        ? new THREE.Vector3(d * 0.46, d * 0.22, d * 0.90)
        : new THREE.Vector3(d * 0.50, d * 0.34, d * 0.85);
      break;
  }
  animateCameraTo(c.clone().add(offset), c.clone(), animate);
}

function focusOnRegion(regionId) {
  const box = new THREE.Box3();
  let found = false;
  for (const entry of submeshEntries) {
    if (entry.meta.region_id === regionId && entry.mesh.visible) {
      box.expandByObject(entry.mesh);
      found = true;
    }
  }
  if (!found) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const dist = Math.max(220, size.length() * 1.9);
  const dir = camera.position.clone().sub(controls.target).normalize();
  if (dir.lengthSq() < 0.01) dir.set(0.4, 0.3, 0.85).normalize();
  animateCameraTo(center.clone().add(dir.multiplyScalar(dist)), center, true);
}

// ============================================================================
// Viewport Raycasting (Hover Tooltip & Click Selection)
// ============================================================================
function setupViewportInteraction(canvas) {
  canvas.addEventListener('pointerdown', (e) => {
    isPointerDown = true;
    pointerDownPos = { x: e.clientX, y: e.clientY };
  });

  window.addEventListener('pointerup', (e) => {
    if (!isPointerDown) return;
    isPointerDown = false;
    const dx = e.clientX - pointerDownPos.x;
    const dy = e.clientY - pointerDownPos.y;
    if (Math.hypot(dx, dy) < 5 && e.target === canvas) {
      const hit = performRaycast(e);
      if (hit) {
        selectRegion(hit.object.userData.regionId);
      } else {
        selectRegion(null);
      }
    }
  });

  canvas.addEventListener('pointermove', (e) => {
    if (isPointerDown) {
      hideTooltip();
      return;
    }
    const hit = performRaycast(e);
    const newHover = hit ? hit.object.userData.regionId : null;
    if (newHover !== state.hoveredRegionId) {
      state.hoveredRegionId = newHover;
      applyColorsAndHighlight();
    }
    if (newHover) {
      canvas.style.cursor = 'pointer';
      showTooltip(newHover, e.clientX, e.clientY);
    } else {
      canvas.style.cursor = 'grab';
      hideTooltip();
    }
  });

  canvas.addEventListener('pointerleave', () => {
    if (state.hoveredRegionId !== null) {
      state.hoveredRegionId = null;
      applyColorsAndHighlight();
    }
    hideTooltip();
  });
}

function performRaycast(e) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointerNDC, camera);
  const visibleMeshes = submeshEntries.filter((x) => x.mesh.visible).map((x) => x.mesh);
  const hits = raycaster.intersectObjects(visibleMeshes, false);

  const planes = getActiveClippingPlanes();
  for (const h of hits) {
    let clipped = false;
    for (const p of planes) {
      if (p.distanceToPoint(h.point) < 0) {
        clipped = true;
        break;
      }
    }
    if (!clipped) return h;
  }
  return null;
}

function showTooltip(regionId, clientX, clientY) {
  const reg = state.regionById.get(regionId);
  if (!reg) return;
  const lobe = state.lobeById.get(reg.macro_lobe_id);
  const tt = document.getElementById('hover-tooltip');

  let extraLine = '';
  if (state.colorMode === 'experiment') {
    const exp = getActiveExperiment();
    const act = getRegionActivity(exp, regionId);
    if (act) {
      const onsetStr = act.onset_ms != null ? `${act.onset_ms.toFixed(0)} ms` : '—';
      extraLine = `<div class="tt-metrics">Taxa: ${act.mean_hz.toFixed(1)} Hz • Latência: ${onsetStr}</div>`;
    }
  } else if (state.colorMode === 'nt') {
    const dom = getDominantNT(reg);
    const pct = fmtPct(reg.nt_fractions?.[dom] ?? 0);
    extraLine = `<div class="tt-metrics">NT Dominante: ${NT_META[dom]?.short || dom} (${pct})</div>`;
  }

  tt.innerHTML = `
    <div class="tt-title">${escapeHtml(reg.name_pt)}</div>
    <div class="tt-sub">${escapeHtml(lobe?.name_pt || '')} • ${fmtInt(reg.neuron_count)} neurônios (${fmtPct(reg.brain_fraction)})</div>
    ${extraLine}
  `;
  tt.classList.remove('hidden');

  const pad = 14;
  const w = tt.offsetWidth || 220;
  const h = tt.offsetHeight || 60;
  const left = Math.min(window.innerWidth - w - 12, clientX + pad);
  const top = Math.min(window.innerHeight - h - 12, clientY + pad);
  tt.style.left = `${left}px`;
  tt.style.top = `${top}px`;
}

function hideTooltip() {
  document.getElementById('hover-tooltip').classList.add('hidden');
}

// ============================================================================
// Selection, Adaptive Presets & Tree Actions
// ============================================================================
function renderAdaptivePresetsUI() {
  const grid = document.getElementById('preset-grid');
  grid.innerHTML = '';

  const keys = ['all', 'no_optic', 'inner_core', 'motor_descending', 'left_only', 'right_only'];
  if (state.hasVnc) {
    keys.push('brain_only', 'vnc_only', 'brain_vnc_bridge');
  }

  for (const key of keys) {
    const p = DISSECTION_PRESETS[key];
    if (!p) continue;
    const btn = document.createElement('button');
    btn.className = `preset-btn${p.cnsOnly ? ' preset-cns' : ''}${state.activePreset === key ? ' active' : ''}`;
    btn.dataset.preset = key;
    btn.textContent = p.label;
    btn.addEventListener('click', () => applyDissectionPreset(key));
    grid.appendChild(btn);
  }
}

function selectRegion(regionId) {
  state.selectedRegionId = regionId;
  if (regionId) {
    const reg = state.regionById.get(regionId);
    if (reg) state.expandedLobes.add(reg.macro_lobe_id);
  }
  applyColorsAndHighlight();
  rebuildTractsGeometry();
  renderRegionTree();
  renderInspector();
}

function applyDissectionPreset(presetKey) {
  state.activePreset = presetKey;
  state.hiddenRegions.clear();
  state.sideFilter = 'all';

  const preset = DISSECTION_PRESETS[presetKey];
  if (preset) {
    const allRegs = state.manifest?.regions || [];
    if (preset.hideLobes) {
      for (const reg of allRegs) {
        if (preset.hideLobes.has(reg.macro_lobe_id)) state.hiddenRegions.add(reg.id);
      }
    }
    if (preset.hideLobePrefix) {
      for (const reg of allRegs) {
        if (reg.macro_lobe_id.startsWith(preset.hideLobePrefix)) state.hiddenRegions.add(reg.id);
      }
    }
    if (preset.showLobePrefix) {
      for (const reg of allRegs) {
        if (!reg.macro_lobe_id.startsWith(preset.showLobePrefix)) state.hiddenRegions.add(reg.id);
      }
    }
    if (preset.showRegions || preset.showLobes) {
      for (const reg of allRegs) {
        const keepReg = preset.showRegions?.has(reg.id) || false;
        const keepLobe = preset.showLobes?.has(reg.macro_lobe_id) || false;
        if (!keepReg && !keepLobe) state.hiddenRegions.add(reg.id);
      }
    }
    if (preset.sideFilter) {
      state.sideFilter = preset.sideFilter;
    }
  }

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === presetKey);
  });

  applyVisibilityAndExplode();
  renderRegionTree();
}

function soloRegion(regionId) {
  const allRegs = state.manifest?.regions || [];
  const alreadySolo = allRegs.every((r) => (r.id === regionId ? !state.hiddenRegions.has(r.id) : state.hiddenRegions.has(r.id)));
  state.hiddenRegions.clear();
  state.sideFilter = 'all';
  if (!alreadySolo) {
    for (const r of allRegs) {
      if (r.id !== regionId) state.hiddenRegions.add(r.id);
    }
    state.activePreset = '';
  } else {
    state.activePreset = 'all';
  }
  document.querySelectorAll('.preset-btn').forEach((b) => b.classList.toggle('active', b.dataset.preset === state.activePreset));
  applyVisibilityAndExplode();
  renderRegionTree();
}

function soloLobe(lobeId) {
  const allRegs = state.manifest?.regions || [];
  const alreadySolo = allRegs.every((r) => (r.macro_lobe_id === lobeId ? !state.hiddenRegions.has(r.id) : state.hiddenRegions.has(r.id)));
  state.hiddenRegions.clear();
  state.sideFilter = 'all';
  if (!alreadySolo) {
    for (const r of allRegs) {
      if (r.macro_lobe_id !== lobeId) state.hiddenRegions.add(r.id);
    }
    state.activePreset = '';
  } else {
    state.activePreset = 'all';
  }
  document.querySelectorAll('.preset-btn').forEach((b) => b.classList.toggle('active', b.dataset.preset === state.activePreset));
  applyVisibilityAndExplode();
  renderRegionTree();
}

// ============================================================================
// UI Rendering: Experiments, Tree, Legend, Inspector
// ============================================================================
function populateExperimentsUI() {
  const select = document.getElementById('experiment-select');
  const badge = document.getElementById('exp-count-badge');
  const exps = state.experimentsData?.experiments || [];
  badge.textContent = String(exps.length);
  select.innerHTML = '';

  if (!exps.length) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = 'Nenhum experimento disponível neste atlas';
    select.appendChild(opt);
    select.disabled = true;
    state.activeExperimentId = null;
    updateExperimentSummaryBox();
    return;
  }

  select.disabled = false;
  for (const exp of exps) {
    const opt = document.createElement('option');
    opt.value = exp.id;
    opt.textContent = exp.name_pt || exp.name_en || exp.id;
    select.appendChild(opt);
  }
  const preferred = exps.find((e) => e.id === 'visual_looming_escape') || exps.find((e) => e.experiment_type === 'stimulation') || exps[0];
  state.activeExperimentId = preferred.id;
  select.value = state.activeExperimentId;
  updateExperimentSummaryBox();
}

function updateExperimentSummaryBox() {
  const box = document.getElementById('experiment-summary');
  const sec = document.getElementById('experiment-section');
  sec.classList.toggle('highlighted', state.colorMode === 'experiment');

  const exp = getActiveExperiment();
  if (!exp) {
    box.classList.add('hidden');
    return;
  }

  const activeN = exp.metrics?.total_active_neurons_mean;
  const spikes = exp.metrics?.total_spikes_mean;
  const dur = exp.stimulus_protocol?.duration_ms;

  box.classList.remove('hidden');
  box.innerHTML = `
    <div>${escapeHtml(exp.description_pt || '')}</div>
    <div class="exp-meta-row">
      ${activeN != null ? `<span>Ativos: ${fmtCompact(activeN)}</span>` : ''}
      ${spikes != null ? `<span>Disparos: ${fmtCompact(spikes)}</span>` : ''}
      ${dur != null ? `<span>Janela: ${dur} ms</span>` : ''}
    </div>
  `;
}

function renderRegionTree() {
  const container = document.getElementById('region-tree');
  if (!state.manifest) return;

  const q = state.searchQuery.trim().toLowerCase();
  const frag = document.createDocumentFragment();

  for (const lobe of state.manifest.macro_lobes || []) {
    const childRegions = (lobe.region_ids || [])
      .map((id) => state.regionById.get(id))
      .filter(Boolean);

    const matchingChildren = q
      ? childRegions.filter((r) =>
          (r.name_pt || '').toLowerCase().includes(q) ||
          (r.name_en || '').toLowerCase().includes(q) ||
          (r.human_analogy_pt || '').toLowerCase().includes(q) ||
          (r.description_pt || '').toLowerCase().includes(q) ||
          (lobe.name_pt || '').toLowerCase().includes(q)
        )
      : childRegions;

    if (q && matchingChildren.length === 0) continue;

    const allHidden = childRegions.every((r) => state.hiddenRegions.has(r.id));
    const expanded = q ? true : state.expandedLobes.has(lobe.id);

    const groupEl = document.createElement('div');
    groupEl.className = `lobe-group ${expanded ? 'expanded' : ''}`;

    const header = document.createElement('div');
    header.className = 'lobe-header';
    header.innerHTML = `
      <span class="lobe-chevron">▶</span>
      <span class="color-dot" style="background:${lobe.color_hex}; color:${lobe.color_hex}"></span>
      <span class="lobe-title" title="${escapeHtml(lobe.name_pt)}">${escapeHtml(lobe.name_pt)}</span>
      <span class="count-pill">${fmtCompact(lobe.neuron_count)}</span>
      <div class="tree-actions">
        <button class="mini-action-btn ${allHidden ? 'off' : ''}" data-action="eye-lobe" title="Mostrar/Ocultar Lobo">${allHidden ? '✕' : '👁'}</button>
        <button class="mini-action-btn" data-action="solo-lobe" title="Isolar Lobo">Solo</button>
      </div>
    `;

    header.addEventListener('click', (e) => {
      const btn = e.target.closest('button');
      if (btn) {
        e.stopPropagation();
        if (btn.dataset.action === 'eye-lobe') {
          if (allHidden) {
            childRegions.forEach((r) => state.hiddenRegions.delete(r.id));
          } else {
            childRegions.forEach((r) => state.hiddenRegions.add(r.id));
          }
          state.activePreset = '';
          applyVisibilityAndExplode();
          renderRegionTree();
        } else if (btn.dataset.action === 'solo-lobe') {
          soloLobe(lobe.id);
        }
        return;
      }
      if (state.expandedLobes.has(lobe.id)) state.expandedLobes.delete(lobe.id);
      else state.expandedLobes.add(lobe.id);
      renderRegionTree();
    });

    const childrenWrap = document.createElement('div');
    childrenWrap.className = 'lobe-children';

    for (const reg of matchingChildren) {
      const isHidden = state.hiddenRegions.has(reg.id);
      const isSel = state.selectedRegionId === reg.id;
      const row = document.createElement('div');
      row.className = `region-row ${isSel ? 'selected' : ''} ${isHidden ? 'hidden-region' : ''}`;
      row.innerHTML = `
        <span class="color-dot" style="background:${reg.color_hex}; color:${reg.color_hex}"></span>
        <span class="region-name" title="${escapeHtml(reg.name_pt)}">${escapeHtml(reg.name_pt)}</span>
        <span class="count-pill">${fmtCompact(reg.neuron_count)}</span>
        <div class="tree-actions">
          <button class="mini-action-btn ${isHidden ? 'off' : ''}" data-action="eye-reg" title="Mostrar/Ocultar Região">${isHidden ? '✕' : '👁'}</button>
          <button class="mini-action-btn" data-action="solo-reg" title="Isolar Região">Solo</button>
        </div>
      `;

      row.addEventListener('click', (e) => {
        const btn = e.target.closest('button');
        if (btn) {
          e.stopPropagation();
          if (btn.dataset.action === 'eye-reg') {
            if (isHidden) state.hiddenRegions.delete(reg.id);
            else state.hiddenRegions.add(reg.id);
            state.activePreset = '';
            applyVisibilityAndExplode();
            renderRegionTree();
          } else if (btn.dataset.action === 'solo-reg') {
            soloRegion(reg.id);
          }
          return;
        }
        selectRegion(reg.id);
      });

      childrenWrap.appendChild(row);
    }

    groupEl.appendChild(header);
    groupEl.appendChild(childrenWrap);
    frag.appendChild(groupEl);
  }

  container.innerHTML = '';
  container.appendChild(frag);
}

function renderLegend() {
  const el = document.getElementById('viewport-legend');
  if (!state.manifest) {
    el.innerHTML = '';
    return;
  }

  if (state.colorMode === 'nt') {
    const items = NT_ORDER.filter((k) => k !== 'unknown').map((k) => `
      <div class="legend-item">
        <span class="color-dot" style="background:${NT_META[k].color}; color:${NT_META[k].color}"></span>
        <span>${NT_META[k].short}</span>
      </div>
    `).join('');
    el.innerHTML = `
      <div class="legend-title">Neurotransmissor Dominante</div>
      <div class="legend-items">${items}</div>
    `;
    return;
  }

  if (state.colorMode === 'experiment') {
    const exp = getActiveExperiment();
    el.innerHTML = `
      <div class="legend-title">Atividade Experimental (Inferno)</div>
      <div class="heatmap-gradient"></div>
      <div class="heatmap-labels">
        <span>0% (Silencioso)</span>
        <span>50%</span>
        <span>100% (Pico)</span>
      </div>
      ${exp ? `<div class="micro-note" style="margin-top:4px">${escapeHtml(exp.name_pt)}</div>` : '<div class="micro-note" style="margin-top:4px">Sem experimento ativo</div>'}
    `;
    return;
  }

  // Anatomy mode
  const items = (state.manifest.macro_lobes || []).map((l) => `
    <div class="legend-item">
      <span class="color-dot" style="background:${l.color_hex}; color:${l.color_hex}"></span>
      <span>${escapeHtml(l.name_pt.split('(')[0].replace(/^VNC\s*[—–-]\s*/i, 'VNC: ').trim())}</span>
    </div>
  `).join('');
  el.innerHTML = `
    <div class="legend-title">${state.hasVnc ? 'Macro-Lobos (Cérebro + VNC)' : 'Macro-Lobos Anatômicos'}</div>
    <div class="legend-items">${items}</div>
  `;
}

// ============================================================================
// Right Scientific Inspector Panel
// ============================================================================
function renderInspector() {
  const el = document.getElementById('inspector-content');
  if (!state.manifest) return;

  if (!state.selectedRegionId) {
    renderWholeBrainInspector(el);
    return;
  }

  const reg = state.regionById.get(state.selectedRegionId);
  if (!reg) {
    renderWholeBrainInspector(el);
    return;
  }
  const lobe = state.lobeById.get(reg.macro_lobe_id);
  const meshVol = reg.extra?.mesh_volume_um3 ?? reg.convex_volume_um3;

  const ntFracs = reg.nt_fractions || {};
  const ntSegments = NT_ORDER.map((k) => {
    const pct = Math.max(0, (ntFracs[k] || 0) * 100);
    if (pct < 0.2) return '';
    return `<div class="nt-segment" style="width:${pct.toFixed(2)}%; background:${NT_META[k].color}" title="${NT_META[k].label}: ${pct.toFixed(1)}%"></div>`;
  }).join('');

  const ntRows = NT_ORDER.filter((k) => (ntFracs[k] || 0) >= 0.001).map((k) => `
    <div class="nt-row">
      <span class="nt-row-left">
        <span class="color-dot" style="background:${NT_META[k].color}; color:${NT_META[k].color}; width:7px; height:7px"></span>
        <span>${NT_META[k].short}</span>
      </span>
      <span class="mono-val-sm">${fmtPct(ntFracs[k])}</span>
    </div>
  `).join('');

  const photoFootnote = reg.id === 'ol_visual_sensory'
    ? `<div class="nt-footnote">Nota biológica: in vivo, fotorreceptores R1–R8 da mosca são <strong>histaminérgicos</strong>; o classificador automático prediz os 6 neurotransmissores canônicos do cérebro central.</div>`
    : '';

  const cellPills = (reg.top_cell_types || []).slice(0, 10).map((ct) => `
    <span class="cell-pill">${escapeHtml(ct.name)} <span>${fmtInt(ct.count)}</span></span>
  `).join('') || '<span class="micro-note">Sem tipos celulares detalhados.</span>';

  const conns = getTopConnections(reg.id, state.connTab, 6);
  const connListHtml = conns.map((c) => {
    const targetReg = state.regionById.get(c.otherId);
    const isExc = c.net >= 0;
    return `
      <div class="conn-item" data-jump-region="${c.otherId}">
        <span class="conn-name" title="${escapeHtml(targetReg?.name_pt || c.otherId)}">
          <span class="color-dot" style="display:inline-block; background:${targetReg?.color_hex || '#64748B'}; color:${targetReg?.color_hex || '#64748B'}; width:7px; height:7px; margin-right:5px"></span>
          ${escapeHtml(targetReg?.name_pt || c.otherId)}
        </span>
        <span class="conn-meta">
          <span>${fmtCompact(c.synapses)}</span>
          <span class="${isExc ? 'pol-exc' : 'pol-inh'}">${isExc ? 'E+' : 'I−'}</span>
        </span>
      </div>
    `;
  }).join('') || '<span class="micro-note">Nenhuma conexão inter-regional significativa.</span>';

  const exps = state.experimentsData?.experiments || [];
  let expChartHtml = '<span class="micro-note">Nenhum experimento virtual carregado para este atlas.</span>';
  if (exps.length) {
    const rows = exps.map((exp) => {
      const act = getRegionActivity(exp, reg.id);
      return { exp, meanHz: act?.mean_hz ?? 0, onset: act?.onset_ms, norm: act?.norm ?? 0 };
    });
    const maxHz = Math.max(1, ...rows.map((r) => r.meanHz));
    expChartHtml = `<div class="exp-bars">` + rows.map((r) => {
      const widthPct = Math.min(100, (r.meanHz / maxHz) * 100);
      const isAct = state.colorMode === 'experiment' && state.activeExperimentId === r.exp.id;
      const onsetTxt = r.onset != null ? ` • ${r.onset.toFixed(0)}ms` : '';
      return `
        <div class="exp-bar-row ${isAct ? 'active-exp' : ''}" data-exp-id="${r.exp.id}" title="Clique para visualizar o Heatmap deste experimento">
          <div class="exp-bar-head">
            <span class="exp-bar-label">${escapeHtml(r.exp.name_pt)}</span>
            <span class="exp-bar-val">${r.meanHz.toFixed(1)} Hz${onsetTxt}</span>
          </div>
          <div class="exp-bar-track">
            <div class="exp-bar-fill" style="width:${widthPct.toFixed(1)}%; background:${infernoHex(Math.max(0.18, r.norm))}"></div>
          </div>
        </div>
      `;
    }).join('') + `</div>`;
  }

  el.innerHTML = `
    <div class="inspector-header">
      <div class="inspector-top-row">
        <span class="lobe-badge">
          <span class="color-dot" style="background:${lobe?.color_hex || '#38BDF8'}; color:${lobe?.color_hex || '#38BDF8'}; width:7px; height:7px"></span>
          ${escapeHtml(lobe?.name_pt?.split('(')[0].trim() || reg.macro_lobe_id)}
        </span>
        <button id="btn-back-global" class="link-btn">← Resumo Global</button>
      </div>
      <div class="inspector-title-pt">${escapeHtml(reg.name_pt)}</div>
      <div class="inspector-title-en">${escapeHtml(reg.name_en)}</div>
      <div class="inspector-action-row">
        <button id="btn-focus-region" class="btn-secondary">Focar Câmera</button>
        <button id="btn-solo-region" class="btn-secondary">Isolar Região</button>
      </div>
    </div>

    <div class="analogy-card">
      <div class="analogy-label">Analogia com o Sistema Nervoso Humano</div>
      <div class="analogy-text">${escapeHtml(reg.human_analogy_pt || '—')}</div>
      ${reg.human_analogy_en ? `<div class="analogy-sub">${escapeHtml(reg.human_analogy_en)}</div>` : ''}
    </div>

    <section class="panel-section">
      <div class="section-header"><h2>Função Biológica &amp; Circuitaria</h2></div>
      <p class="desc-text">${escapeHtml(reg.description_pt || 'Sem descrição disponível.')}</p>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Métricas Quantitativas</h2></div>
      <div class="metrics-grid">
        <div class="metric-card">
          <span class="metric-label">Neurônios</span>
          <span class="metric-value">${fmtInt(reg.neuron_count)}</span>
          <span class="metric-sub">${fmtPct(reg.brain_fraction)} do atlas</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Volume 3D</span>
          <span class="metric-value">${fmtVol(meshVol)}</span>
          <span class="metric-sub">Malha volumétrica</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Sinapses Internas</span>
          <span class="metric-value">${fmtCompact(reg.internal_synapses)}</span>
          <span class="metric-sub">${fmtCompact(reg.internal_edges)} arestas</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Entrada / Saída</span>
          <span class="metric-value">${fmtCompact(reg.incoming_synapses)} / ${fmtCompact(reg.outgoing_synapses)}</span>
          <span class="metric-sub">Sinapses inter-regiões</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Razão E / I</span>
          <span class="metric-value" style="font-size:12px">${fmtEI(reg.ei_ratio_synapses)}</span>
          <span class="metric-sub">Sinapses E : I</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Hub / PageRank</span>
          <span class="metric-value">${(reg.hub_score ?? 0).toFixed(3)}</span>
          <span class="metric-sub">PR: ${(reg.pagerank_region ?? 0).toFixed(4)}</span>
        </div>
      </div>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Perfil de Neurotransmissores</h2></div>
      <div class="nt-stacked-bar">${ntSegments}</div>
      <div class="nt-breakdown">${ntRows}</div>
      ${photoFootnote}
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Principais Tipos Celulares</h2></div>
      <div class="pills-wrap">${cellPills}</div>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Top Conexões Sinápticas</h2></div>
      <div class="conn-tabs">
        <button class="conn-tab ${state.connTab === 'in' ? 'active' : ''}" data-conn-tab="in">Entrada (Recebe de)</button>
        <button class="conn-tab ${state.connTab === 'out' ? 'active' : ''}" data-conn-tab="out">Saída (Projeta para)</button>
      </div>
      <div class="conn-list">${connListHtml}</div>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Resposta nos Experimentos Virtuais</h2></div>
      ${expChartHtml}
    </section>
  `;

  el.querySelector('#btn-back-global')?.addEventListener('click', () => selectRegion(null));
  el.querySelector('#btn-focus-region')?.addEventListener('click', () => focusOnRegion(reg.id));
  el.querySelector('#btn-solo-region')?.addEventListener('click', () => soloRegion(reg.id));

  el.querySelectorAll('.conn-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.connTab = btn.dataset.connTab;
      renderInspector();
    });
  });

  el.querySelectorAll('[data-jump-region]').forEach((row) => {
    row.addEventListener('click', () => selectRegion(row.dataset.jumpRegion));
  });

  el.querySelectorAll('[data-exp-id]').forEach((row) => {
    row.addEventListener('click', () => {
      const expId = row.dataset.expId;
      state.activeExperimentId = expId;
      document.getElementById('experiment-select').value = expId;
      setColorMode('experiment');
      updateExperimentSummaryBox();
      renderInspector();
    });
  });
}

function getGlobalNtFractions(gs) {
  if (gs.neurotransmitter_fractions) return gs.neurotransmitter_fractions;
  const counts = gs.nt_counts || gs.neurotransmitter_counts;
  if (!counts) return {};
  const total = Object.values(counts).reduce((acc, v) => acc + (Number(v) || 0), 0);
  if (total <= 0) return {};
  const out = {};
  for (const [k, v] of Object.entries(counts)) {
    out[k] = (Number(v) || 0) / total;
  }
  return out;
}

function renderWholeBrainInspector(el) {
  const m = state.manifest;
  const gs = m.global_stats || {};
  const ntFracs = getGlobalNtFractions(gs);
  const eiRatio = gs.global_ei_ratio_synapses ?? gs.ei_ratio_synapses;

  const ntSegments = NT_ORDER.map((k) => {
    const pct = Math.max(0, (ntFracs[k] || 0) * 100);
    if (pct < 0.2) return '';
    return `<div class="nt-segment" style="width:${pct.toFixed(2)}%; background:${NT_META[k].color}" title="${NT_META[k].label}: ${pct.toFixed(1)}%"></div>`;
  }).join('');

  const ntRows = NT_ORDER.filter((k) => (ntFracs[k] || 0) >= 0.001).map((k) => `
    <div class="nt-row">
      <span class="nt-row-left">
        <span class="color-dot" style="background:${NT_META[k].color}; color:${NT_META[k].color}; width:7px; height:7px"></span>
        <span>${NT_META[k].short}</span>
      </span>
      <span class="mono-val-sm">${fmtPct(ntFracs[k])}</span>
    </div>
  `).join('');

  const lobeCards = (m.macro_lobes || []).map((l) => `
    <div class="conn-item" data-jump-lobe="${l.id}">
      <span class="conn-name">
        <span class="color-dot" style="display:inline-block; background:${l.color_hex}; color:${l.color_hex}; width:8px; height:8px; margin-right:6px"></span>
        ${escapeHtml(l.name_pt.split('(')[0].trim())}
      </span>
      <span class="conn-meta">${fmtCompact(l.neuron_count)} (${fmtPct(l.brain_fraction)})</span>
    </div>
  `).join('');

  const cnsBridgeBlock = gs.cervical_connective
    ? `
      <section class="panel-section">
        <div class="section-header"><h2>Conectivo Cervical (Cérebro ↔ VNC)</h2></div>
        <div class="metrics-grid">
          <div class="metric-card">
            <span class="metric-label">Cérebro → VNC</span>
            <span class="metric-value">${fmtCompact(gs.cervical_connective.total_brain_to_vnc_synapses)}</span>
            <span class="metric-sub">${fmtInt(gs.cervical_connective.dn_neuron_count)} DNs descendentes</span>
          </div>
          <div class="metric-card">
            <span class="metric-label">VNC → Cérebro</span>
            <span class="metric-value">${fmtCompact(gs.cervical_connective.total_vnc_to_brain_synapses)}</span>
            <span class="metric-sub">${fmtInt(gs.cervical_connective.an_neuron_count)} ANs ascendentes</span>
          </div>
        </div>
      </section>
    `
    : '';

  el.innerHTML = `
    <div class="inspector-header">
      <span class="lobe-badge">${state.hasVnc ? 'Resumo Global — SNC Completo' : 'Resumo Global do Conectoma'}</span>
      <div class="inspector-title-pt">${escapeHtml(m.title_pt || m.title_en)}</div>
      <div class="inspector-title-en">${escapeHtml(m.species_or_model)}</div>
    </div>

    <div class="analogy-card">
      <div class="analogy-label">Dica de Exploração da Constelação</div>
      <div class="analogy-text" style="font-size:12.5px">Clique em qualquer aglomerado estelar ou região 3D para acender suas conexões sinápticas e inspecionar sua anatomia.</div>
      <div class="analogy-sub">Alterne entre Constelação, Híbrido, Lobos, Raio-X e Fluxo Animado na barra superior do viewport.</div>
    </div>

    <section class="panel-section">
      <div class="section-header"><h2>Visão Geral</h2></div>
      <p class="desc-text">${escapeHtml(m.description_pt || '')}</p>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Estatísticas Globais</h2></div>
      <div class="metrics-grid">
        <div class="metric-card">
          <span class="metric-label">Neurônios</span>
          <span class="metric-value">${fmtInt(gs.total_neurons)}</span>
          <span class="metric-sub">${gs.vnc_neurons ? `${fmtCompact(gs.brain_neurons)} cérebro • ${fmtCompact(gs.vnc_neurons)} VNC` : `${m.regions.length} sub-regiões`}</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Sinapses Totais</span>
          <span class="metric-value">${fmtCompact(gs.total_synapses_raw ?? gs.total_synapses)}</span>
          <span class="metric-sub">${fmtCompact(gs.total_edges_raw ?? gs.total_edges)} conexões</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Razão E / I Global</span>
          <span class="metric-value">${fmtEI(eiRatio)}</span>
          <span class="metric-sub">Excitatório : Inibitório</span>
        </div>
        <div class="metric-card">
          <span class="metric-label">Volume 3D Total</span>
          <span class="metric-value">${fmtVol(gs.total_mesh_volume_um3)}</span>
          <span class="metric-sub">${gs.total_submeshes || submeshEntries.length} sub-malhas</span>
        </div>
      </div>
    </section>

    ${cnsBridgeBlock}

    <section class="panel-section">
      <div class="section-header"><h2>Neurotransmissores Globais</h2></div>
      <div class="nt-stacked-bar">${ntSegments}</div>
      <div class="nt-breakdown">${ntRows}</div>
    </section>

    <section class="panel-section">
      <div class="section-header"><h2>Macro-Lobos (${m.macro_lobes.length})</h2></div>
      <div class="conn-list">${lobeCards}</div>
    </section>
  `;

  el.querySelectorAll('[data-jump-lobe]').forEach((row) => {
    row.addEventListener('click', () => {
      const lobe = state.lobeById.get(row.dataset.jumpLobe);
      if (lobe?.region_ids?.[0]) selectRegion(lobe.region_ids[0]);
    });
  });
}

function getTopConnections(regionId, direction = 'in', limit = 6) {
  const cm = state.manifest?.connectivity_matrix;
  if (!cm?.region_ids || !cm.synapses) return [];
  const ids = cm.region_ids;
  const idx = ids.indexOf(regionId);
  if (idx < 0) return [];

  const list = [];
  for (let j = 0; j < ids.length; j++) {
    if (j === idx) continue;
    const syn = direction === 'in' ? cm.synapses[j][idx] : cm.synapses[idx][j];
    if (!syn || syn <= 0) continue;
    const net = cm.net_signed_weight
      ? (direction === 'in' ? cm.net_signed_weight[j][idx] : cm.net_signed_weight[idx][j])
      : syn;
    list.push({ otherId: ids[j], synapses: syn, net });
  }
  list.sort((a, b) => b.synapses - a.synapses);
  return list.slice(0, limit);
}

// ============================================================================
// Live Anatomical Orientation Gizmo & Dynamic Scale Bar
// ============================================================================
const gizmoCanvas = document.getElementById('orientation-gizmo');
const gizmoCtx = gizmoCanvas.getContext('2d');
const _invQuat = new THREE.Quaternion();
const _vAxis = new THREE.Vector3();

function drawOrientationGizmo() {
  const w = gizmoCanvas.width;
  const h = gizmoCanvas.height;
  const cx = w / 2;
  const cy = h / 2;
  const r = 27;

  gizmoCtx.clearRect(0, 0, w, h);

  gizmoCtx.beginPath();
  gizmoCtx.arc(cx, cy, r + 9, 0, Math.PI * 2);
  gizmoCtx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  gizmoCtx.lineWidth = 1;
  gizmoCtx.stroke();

  _invQuat.copy(camera.quaternion).invert();

  const axes = [
    { vec: [1, 0, 0],  posLabel: 'R', negLabel: 'L', color: '#f87171' },
    { vec: [0, 1, 0],  posLabel: 'D', negLabel: 'V', color: '#34d399' },
    { vec: [0, 0, 1],  posLabel: 'A', negLabel: 'P', color: '#38bdf8' },
  ];

  const projected = [];
  for (const ax of axes) {
    _vAxis.set(ax.vec[0], ax.vec[1], ax.vec[2]).applyQuaternion(_invQuat);
    projected.push({
      x: _vAxis.x, y: -_vAxis.y, z: _vAxis.z,
      label: ax.posLabel, color: ax.color, positive: true,
    });
    projected.push({
      x: -_vAxis.x, y: _vAxis.y, z: -_vAxis.z,
      label: ax.negLabel, color: ax.color, positive: false,
    });
  }

  projected.sort((a, b) => a.z - b.z);

  for (const p of projected) {
    const ex = cx + p.x * r;
    const ey = cy + p.y * r;
    gizmoCtx.beginPath();
    gizmoCtx.moveTo(cx, cy);
    gizmoCtx.lineTo(ex, ey);
    gizmoCtx.strokeStyle = p.positive ? p.color : 'rgba(148, 163, 184, 0.32)';
    gizmoCtx.lineWidth = p.positive ? 2 : 1;
    gizmoCtx.stroke();

    if (p.positive || p.z > 0.15) {
      const lx = cx + p.x * (r + 8);
      const ly = cy + p.y * (r + 8);
      gizmoCtx.font = p.positive ? '700 10px "Segoe UI", sans-serif' : '600 9px "Segoe UI", sans-serif';
      gizmoCtx.fillStyle = p.positive ? p.color : '#94a3b8';
      gizmoCtx.textAlign = 'center';
      gizmoCtx.textBaseline = 'middle';
      gizmoCtx.fillText(p.label, lx, ly);
    }
  }
}

function updateScaleBar() {
  const dist = camera.position.distanceTo(controls.target);
  const vFovRad = THREE.MathUtils.degToRad(camera.fov);
  const visibleHeightUm = 2 * Math.tan(vFovRad / 2) * dist;
  const pxPerUm = renderer.domElement.clientHeight / Math.max(1e-3, visibleHeightUm);

  const candidates = [20, 50, 100, 200, 500];
  let chosen = 100;
  for (const c of candidates) {
    const px = c * pxPerUm;
    if (px >= 42 && px <= 115) {
      chosen = c;
      break;
    }
    if (px > 115) {
      chosen = candidates[0];
      break;
    }
    chosen = c;
  }
  const barPx = Math.max(24, Math.min(120, Math.round(chosen * pxPerUm)));
  document.getElementById('scale-bar-line').style.width = `${barPx}px`;
  document.getElementById('scale-bar-label').textContent = `${chosen} µm`;
}

// ============================================================================
// UI Controls Binding
// ============================================================================
function syncDisplayModeButtons() {
  document.querySelectorAll('#display-mode-bar .display-mode-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.display === state.displayMode);
  });
}

function syncColorModeButtons() {
  document.querySelectorAll('#color-mode-control .seg-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === state.colorMode);
  });
}

function setDisplayMode(mode) {
  if (!VALID_DISPLAY_MODES.has(mode)) return;
  state.displayMode = mode;
  syncDisplayModeButtons();
  applyDisplayModeVisibility();
  applyColorsAndHighlight();
}

function setColorMode(mode) {
  if (!VALID_COLOR_MODES.has(mode)) return;
  state.colorMode = mode;
  syncColorModeButtons();
  updateExperimentSummaryBox();
  applyColorsAndHighlight();
  renderLegend();
}

function setAutoOrbit(enabled) {
  state.autoOrbit = Boolean(enabled);
  if (controls) controls.autoRotate = state.autoOrbit;
  document.getElementById('btn-toggle-orbit')?.classList.toggle('active', state.autoOrbit);
  document.getElementById('btn-toggle-orbit-panel')?.classList.toggle('active', state.autoOrbit);
}

function bindUIEvents() {
  // Atlas selector
  document.getElementById('atlas-select').addEventListener('change', (e) => {
    if (e.target.value) loadAtlas(e.target.value);
  });

  // 5-Mode Display Selector
  document.querySelectorAll('#display-mode-bar .display-mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => setDisplayMode(btn.dataset.display));
  });

  // Panel Collapse toggles
  document.getElementById('btn-toggle-left').addEventListener('click', (e) => {
    const panel = document.getElementById('left-panel');
    const collapsed = panel.classList.toggle('collapsed');
    document.body.classList.toggle('left-collapsed', collapsed);
    e.currentTarget.classList.toggle('active', !collapsed);
  });

  document.getElementById('btn-toggle-right').addEventListener('click', (e) => {
    const panel = document.getElementById('right-panel');
    const collapsed = panel.classList.toggle('collapsed');
    document.body.classList.toggle('right-collapsed', collapsed);
    e.currentTarget.classList.toggle('active', !collapsed);
  });

  // Color Mode segmented control
  document.querySelectorAll('#color-mode-control .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => setColorMode(btn.dataset.mode));
  });

  // Experiment dropdown
  document.getElementById('experiment-select').addEventListener('change', (e) => {
    state.activeExperimentId = e.target.value;
    setColorMode('experiment');
    renderInspector();
  });

  // Top overlay toggles
  document.getElementById('btn-toggle-tracts').addEventListener('click', (e) => {
    state.showTracts = !state.showTracts;
    e.currentTarget.classList.toggle('active', state.showTracts);
    tractsGroup.visible = state.showTracts;
  });

  document.getElementById('btn-toggle-orbit').addEventListener('click', () => {
    setAutoOrbit(!state.autoOrbit);
  });

  document.getElementById('btn-toggle-orbit-panel').addEventListener('click', () => {
    setAutoOrbit(!state.autoOrbit);
  });

  document.getElementById('btn-toggle-grid').addEventListener('click', (e) => {
    state.showGrid = !state.showGrid;
    e.currentTarget.classList.toggle('active', state.showGrid);
    referenceGrid.visible = state.showGrid;
  });

  // Constellation controls
  document.getElementById('slider-star-size').addEventListener('input', (e) => {
    const pct = Number(e.target.value);
    state.starScale = pct / 100;
    document.getElementById('val-star-size').textContent = `${pct}%`;
    if (neuronsPoints?.material?.uniforms?.uStarScale) {
      neuronsPoints.material.uniforms.uStarScale.value = state.starScale;
    }
  });

  document.getElementById('slider-filament-glow').addEventListener('input', (e) => {
    const pct = Number(e.target.value);
    state.filamentGlow = pct / 100;
    document.getElementById('val-filament-glow').textContent = `${pct}%`;
    updateFilamentDrawRange();
  });

  document.getElementById('btn-toggle-halo').addEventListener('click', (e) => {
    state.showHalo = !state.showHalo;
    e.currentTarget.classList.toggle('active', state.showHalo);
    applyColorsAndHighlight();
  });

  // Screenshot PNG
  document.getElementById('btn-screenshot').addEventListener('click', () => {
    renderer.render(scene, camera);
    const url = renderer.domElement.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `NeuroAtlas3D_${state.currentAtlasId || 'atlas'}_${state.displayMode}.png`;
    a.click();
  });

  // Explode slider
  document.getElementById('slider-explode').addEventListener('input', (e) => {
    const pct = Number(e.target.value);
    state.explode = pct / 100;
    document.getElementById('val-explode').textContent = `${pct}%`;
    applyVisibilityAndExplode();
  });

  // Opacity slider
  document.getElementById('slider-opacity').addEventListener('input', (e) => {
    const pct = Number(e.target.value);
    state.opacity = pct / 100;
    document.getElementById('val-opacity').textContent = `${pct}%`;
    applyColorsAndHighlight();
  });

  // Clipping Planes
  for (const axis of ['x', 'y', 'z']) {
    const cb = document.getElementById(`clip-${axis}-enable`);
    const sl = document.getElementById(`clip-${axis}-slider`);
    const vl = document.getElementById(`clip-${axis}-val`);

    cb.addEventListener('change', () => {
      state.clip[axis].enabled = cb.checked;
      sl.disabled = !cb.checked;
      vl.textContent = cb.checked ? `${sl.value}µm` : 'OFF';
      updateClippingPlanes();
    });

    sl.addEventListener('input', () => {
      state.clip[axis].value = Number(sl.value);
      vl.textContent = `${sl.value}µm`;
      updateClippingPlanes();
    });
  }

  document.getElementById('btn-reset-slices').addEventListener('click', () => {
    if (state.manifest) configureClipSlidersFromManifest(state.manifest);
  });

  document.getElementById('btn-reset-dissection').addEventListener('click', () => {
    state.explode = 0;
    state.opacity = 0.92;
    document.getElementById('slider-explode').value = '0';
    document.getElementById('val-explode').textContent = '0%';
    document.getElementById('slider-opacity').value = '92';
    document.getElementById('val-opacity').textContent = '92%';
    if (state.manifest) configureClipSlidersFromManifest(state.manifest);
    applyDissectionPreset('all');
    applyColorsAndHighlight();
  });

  // Top N Tracts slider
  document.getElementById('slider-tracts').addEventListener('input', (e) => {
    state.topNTracts = Number(e.target.value);
    document.getElementById('val-tracts').textContent = String(state.topNTracts);
    rebuildTractsGeometry();
  });

  // Region Tree Search
  document.getElementById('region-search').addEventListener('input', (e) => {
    state.searchQuery = e.target.value;
    renderRegionTree();
  });

  // Camera Presets
  document.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.addEventListener('click', () => setCameraPreset(btn.dataset.cam, true));
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === 'Escape') {
      selectRegion(null);
    } else if (e.key === 'r' || e.key === 'R') {
      setCameraPreset('reset', true);
    } else if (e.key === '1') {
      setDisplayMode('constellation');
    } else if (e.key === '2') {
      setDisplayMode('hybrid');
    } else if (e.key === '3') {
      setDisplayMode('volumetric');
    } else if (e.key === '4') {
      setDisplayMode('wireframe');
    } else if (e.key === '5') {
      setDisplayMode('pulse');
    }
  });
}

// ============================================================================
// Main Animation Loop
// ============================================================================
let lastTime = performance.now();
let elapsedSec = 0;

function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;
  elapsedSec += dt;

  if (neuronsPoints?.material?.uniforms?.uTime) {
    neuronsPoints.material.uniforms.uTime.value = elapsedSec;
  }

  if (state.displayMode === 'pulse') {
    updatePulsesAnimation(dt, elapsedSec);
  }

  if (camAnim.active) {
    camAnim.t += dt / camAnim.duration;
    const ease = 1 - Math.pow(1 - Math.min(1, camAnim.t), 3);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (camAnim.t >= 1) camAnim.active = false;
  }

  controls.update();
  renderer.render(scene, camera);
  drawOrientationGizmo();
  updateScaleBar();
}

// ============================================================================
// Bootstrap
// ============================================================================
initThree();
bindUIEvents();
requestAnimationFrame(animate);
loadAtlasIndex();
