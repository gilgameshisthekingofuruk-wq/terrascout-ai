# Palantir-Style CSS Theme

**File**: `src/styles_professional.css` (3040 lines, 94.4 KB)
**Loaded by**: `app.py` via `st.markdown(open(...).read(), unsafe_allow_html=True)`

## Architecture

The stylesheet is organised in **3 stacked layers**:

```
Layer 1: Base palette + variables           (lines 1-200)
Layer 2: Component skins                    (lines 200-2100)
   ├─ Tab headers, buttons, inputs, metrics
   ├─ Tabs, sidebar, dataframes, expanders
   ├─ Alerts, progress, sliders, scrollbars
   └─ File uploader, module cards, sections
Layer 3: Page-specific overlays             (lines 2100-2598)
   ├─ Intelligence Dossier (purple classified)
   ├─ Executive Brief (red classified)
   ├─ Fusion Console (mesh-rotate hero)
   ├─ Phase 3 (VIKOR/Markov/Entropy/Pareto)
   ├─ Phase 4 (Game Theory/CA/GA/Wavelet)
   └─ Strategic Planner
Layer 4: PALANTIR FOUNDRY OVERLAY (final)   (lines 2598-3038)
   └─ Sharper, denser, mono-everywhere — wins all conflicts
```

The Foundry overlay at the end uses `!important` to systematically override
the earlier layers and unify the look across all pages.

## Color palette

```css
/* Primary brand */
--primary: #00d4ff;          /* signal cyan */
--primary-glow: rgba(0,212,255,0.18);

/* Status (Palantir Foundry) */
--pal-cyan:  #5ee0ff;        /* primary action */
--pal-gold:  #ffb86b;        /* caution / metric highlight */
--pal-amber: #ff9f1a;        /* warning */
--pal-red:   #ff4d5e;        /* critical */
--pal-green: #4ade80;        /* success */

/* Backgrounds */
--pal-bg:       #06080d;     /* deepest */
--pal-bg-2:     #0a0e15;
--pal-bg-panel: #0d1118;     /* card body */
--pal-bg-card:  #11151d;

/* Text */
--pal-text:     #e6ecf3;
--pal-text-mid: #9aa6b8;
--pal-text-dim: #5d6776;

/* Lines */
--pal-line:        rgba(220,230,245,0.06);
--pal-line-strong: rgba(220,230,245,0.14);
```

## Typography

Two webfonts loaded from Google Fonts:
- **Inter** (300/400/500/600/700/800/900) — body text
- **JetBrains Mono** (400/500/600/700) — headers, labels, numerics

Numeric tabular alignment via `font-feature-settings: "ss01", "cv01", "tnum"`.

All headings (`h1-h5`) are uppercase with `letter-spacing: 0.08em-0.16em`
and rendered in JetBrains Mono — engineering log feel.

## Distinctive signature elements

### `.pal-frame` HUD corner brackets

```css
.pal-frame {
    position: relative;
    background: var(--pal-bg-panel);
    border: 1px solid var(--pal-line);
    border-radius: 4px;
    padding: 14px;
}
.pal-frame::before {
    /* Top-left corner bracket */
    content: ""; position: absolute;
    top: -1px; left: -1px;
    width: 12px; height: 12px;
    border-top: 1px solid var(--pal-cyan-dim);
    border-left: 1px solid var(--pal-cyan-dim);
}
.pal-frame::after {
    /* Bottom-right corner bracket */
    bottom: -1px; right: -1px;
    border-bottom: 1px solid var(--pal-cyan-dim);
    border-right: 1px solid var(--pal-cyan-dim);
}
```

### Scan-line texture

```css
.stApp::before {
    content: ""; position: fixed; inset: 0;
    pointer-events: none;
    background: repeating-linear-gradient(
        180deg,
        rgba(94,224,255,0.012) 0px, 1px,
        transparent 1px, 3px
    );
    z-index: 0; opacity: 0.5;
}
```

A 1px scan line every 3px at 1.2% opacity — visible only on careful look,
adds a subtle CRT-monitor texture across the whole app.

### Grid background

```css
.stApp {
    background:
        linear-gradient(rgba(94,224,255,0.012) 1px, transparent 1px) 0 0/40px 40px,
        linear-gradient(90deg, rgba(94,224,255,0.012) 1px, transparent 1px) 0 0/40px 40px,
        radial-gradient(ellipse at top, #0a0e15 0%, #06080d 60%, #04060a 100%);
}
```

A 40×40 px engineering grid drawn with very low opacity, plus a radial
vignette that brightens the top of the viewport.

### Status LEDs

```css
@keyframes ops-pulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 4px currentColor; }
    50%      { opacity: 0.5; box-shadow: 0 0 12px currentColor, 0 0 24px currentColor; }
}
.ops-led {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    animation: ops-pulse 2s ease-in-out infinite;
}
.ops-led-green { background: var(--ops-green); color: var(--ops-green); }
.ops-led-amber { background: var(--ops-amber); color: var(--ops-amber); }
/* + red, cyan */
```

Used for system status, source health, refresh staleness.

### Animated heroes

| Hero | Animation | Where |
|---|---|---|
| Command Hero | radial pulse 8s | Command Center page header |
| Fusion Hero | 4-color mesh-rotate 12s + particle-float 3s | Fusion Console |
| Dossier Header | conic sweep 8s | Intelligence Dossier |
| Exec Header | conic sweep 10s | Executive Brief |

## Streamlit-specific overrides

Because Streamlit's default look is light-themed and rounded, we override
many components with `!important`:

```css
.stApp button[kind="primary"],
.stApp div.stButton > button {
    background: rgba(94, 224, 255, 0.04) !important;
    border: 1px solid rgba(94, 224, 255, 0.22) !important;
    color: var(--pal-cyan) !important;
    border-radius: 4px !important;     /* sharp corners */
    font-family: var(--pal-mono) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}

[data-testid="stMetricValue"] {
    font-family: var(--pal-mono) !important;
    font-variant-numeric: tabular-nums !important;
    /* important for telemetry data alignment */
}
```

## Responsive

```css
@media (max-width: 1024px) { /* tablet */ }
@media (max-width: 768px)  { /* mobile */
    .module-card { min-height: 100px; padding: var(--space-3); }
    .module-card .module-icon { font-size: 2rem; }
    .coord-display { font-size: 0.68rem; ... }
}
```

Mobile breakpoints adjust card densities and font sizes; 3D globe and
Plotly charts are intrinsically responsive (`use_container_width=True`).

## Streamlit theme integration

`.streamlit/config.toml`:
```toml
[theme]
base = "dark"
primaryColor = "#06b6d4"
backgroundColor = "#0a0e1a"
secondaryBackgroundColor = "#111827"
textColor = "#e8ecf4"
font = "sans serif"
```

Streamlit-native widgets pick up this theme even before our CSS loads,
so the brief flash on first render still looks dark-themed.

## Performance

The CSS is loaded once via `st.markdown(unsafe_allow_html=True)` at the
top of `app.py`. After parsing, it's inlined in the first HTML response.
Subsequent reruns don't re-parse — the browser caches the `<style>` block.

3040 lines compress to ~12 KB gzipped. No build step required.

## Customising

To tweak the palette globally, override the CSS variables at the top of
`styles_professional.css`:

```css
:root {
    --pal-cyan: #YOUR_COLOR;
    /* … */
}
```

Or load an additional stylesheet *after* `styles_professional.css` in
`app.py` to override specific rules — the cascade order ensures yours wins.
