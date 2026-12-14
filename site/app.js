/* ==========================================================================
   glm-vx — Interactive controls (vanilla JS, zero dependencies)
   ========================================================================== */
(function () {
  'use strict';

  /* ------------------------------------------------------------------------
     1. Light / Dark Theme Toggle
     ------------------------------------------------------------------------ */
  var themeToggle = document.getElementById('theme-toggle');
  var iconSun = document.getElementById('theme-icon-sun');
  var iconMoon = document.getElementById('theme-icon-moon');
  var mediaDark = window.matchMedia('(prefers-color-scheme: dark)');

  function currentTheme() {
    var attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    return mediaDark.matches ? 'dark' : 'light';
  }

  function syncThemeUI() {
    var mode = currentTheme();
    if (iconSun && iconMoon) {
      iconSun.hidden = mode === 'light';
      iconMoon.hidden = mode === 'dark';
    }
    if (themeToggle) {
      themeToggle.setAttribute(
        'aria-label',
        mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
      );
    }
  }

  if (themeToggle) {
    themeToggle.addEventListener('click', function () {
      var next = currentTheme() === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('glm-vx-theme', next);
      } catch (e) {}
      syncThemeUI();
    });
  }

  if (mediaDark.addEventListener) {
    mediaDark.addEventListener('change', syncThemeUI);
  }
  syncThemeUI();

  /* ------------------------------------------------------------------------
     2. Mobile Navigation Menu
     ------------------------------------------------------------------------ */
  var menuToggle = document.getElementById('menu-toggle');
  var siteNav = document.getElementById('site-nav');

  function closeMenu() {
    if (!siteNav || !menuToggle) return;
    siteNav.classList.remove('is-open');
    menuToggle.setAttribute('aria-expanded', 'false');
  }

  if (menuToggle && siteNav) {
    menuToggle.addEventListener('click', function () {
      var open = siteNav.classList.toggle('is-open');
      menuToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });

    siteNav.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', closeMenu);
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') closeMenu();
    });
  }

  /* ------------------------------------------------------------------------
     3. Interactive Serving Architecture Inspector
     ------------------------------------------------------------------------ */
  var stageData = {
    front: {
      title: 'glm-vx-front (front/) — Confined Network Edge',
      body:
        'Reads every byte from the network on 127.0.0.1 by default and serves only three routes ' +
        '(GET /health, GET /v1/models, POST /v1/completions). Tokenizes prompts from tokenizer.json as data so ' +
        'the engine receives only token IDs over fixed binary frames on stdin/stdout. Built with ' +
        'vxc --no-trusted-code: connection handlers hold no &Files, no &Network, and no Environment.',
      tags: [
        { text: '--no-trusted-code', kind: 'badge--served' },
        { text: 'No Python / HF tokenizers', kind: 'badge--neutral' },
        { text: '1 MiB body · 16 KiB headers', kind: 'badge--neutral' }
      ]
    },
    reader: {
      title: 'reader/ — Checked Model Table & Shard Headers',
      body:
        'Parses config.json, the checkpoint index, and every safetensors shard header with access scoped to the ' +
        'model directory only. Produces a fixed-format tensor table with verified byte offsets; the engine maps ' +
        'each FP8 weight tensor straight to GPU memory with no pickle and no remote code execution.',
      tags: [
        { text: '--no-trusted-code', kind: 'badge--served' },
        { text: 'Zero pickle / torch.load', kind: 'badge--neutral' },
        { text: '756 GB block FP8 checkpoint', kind: 'badge--neutral' }
      ]
    },
    serve: {
      title: 'glm-vx-serve (host/glm_serve & host/glm_decode) — Multi-Rank Vx Host',
      body:
        'Runs one Vx process per GPU for TP=8 with zero Python runtime. Rank 0 owns processes (to spawn ' +
        'glm-vx-front and ranks 1–7), files, and NCCL network; followers read rank 0 commands on stdin. Both ' +
        'glm_serve and glm_decode compile under --no-trusted-code. The decode loop runs on device (device_decode).',
      tags: [
        { text: '1 process per GPU (TP8)', kind: 'badge--served' },
        { text: 'Fixed binary pipe frames', kind: 'badge--neutral' },
        { text: 'Zero Python at serve time', kind: 'badge--neutral' }
      ]
    },
    gpusys: {
      title: 'host/gpu_sys — Safe CUDA Bindings & Graph Lifetimes',
      body:
        'The only trusted CUDA binding package (verified via vxc --audit). Wraps the CUDA driver API, streams, ' +
        'events, CUDA graphs, tensor maps, Vx peer buffers, and cuBLASLt (used for prefill and batched dense ' +
        'linears). Tracks graph lifetimes per Gpu::primary so memory dropped after capture is freed only after ' +
        'the last referencing CUDA graph drops.',
      tags: [
        { text: 'Trusted FFI boundary', kind: 'badge--kernel' },
        { text: 'Deferred graph frees', kind: 'badge--neutral' },
        { text: 'cuBLASLt', kind: 'badge--neutral' }
      ]
    },
    kernels: {
      title: '76 Vx GPU Kernels (gpu/spawn/ & gpu/) — Direct to PTX',
      body:
        'Every kernel glm-vx-serve launches is Vx source compiled by vxc through MLIR and LLVM NVPTX—no CUDA C++. ' +
        'In the November profile, a batch-1 decode step ran 1,521 launches inside one CUDA graph (vs SGLang\'s ' +
        '2,280). The 8×H200 results ran with the default PTX MoE down kernel. With ' +
        '--moe-mma vx16 on main, only two small pieces of inline PTX remain in batch-1 decode: the ~45-instr ' +
        'routing helper and one mov.u32 %laneid.',
      tags: [
        { text: '76 Vx kernel sources', kind: 'badge--served' },
        { text: '1,521 launches / step', kind: 'badge--kernel' },
        { text: 'CPU + GPU dual target', kind: 'badge--neutral' }
      ]
    }
  };

  var pipeNodes = document.querySelectorAll('.pipe-node');
  var pipeTitle = document.getElementById('pipe-detail-title');
  var pipeBody = document.getElementById('pipe-detail-body');
  var pipeTags = document.getElementById('pipe-detail-tags');

  pipeNodes.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var key = btn.getAttribute('data-stage');
      var info = stageData[key];
      if (!info) return;

      pipeNodes.forEach(function (other) {
        other.setAttribute('aria-pressed', other === btn ? 'true' : 'false');
      });

      if (pipeTitle) pipeTitle.textContent = info.title;
      if (pipeBody) pipeBody.textContent = info.body;
      if (pipeTags) {
        pipeTags.innerHTML = '';
        info.tags.forEach(function (tag) {
          var span = document.createElement('span');
          span.className = 'badge ' + tag.kind;
          span.textContent = tag.text;
          pipeTags.appendChild(span);
        });
      }
    });
  });

  /* ------------------------------------------------------------------------
     4. Accessible Tablist for PTX-vs-Vx Compiler Case Studies
     ------------------------------------------------------------------------ */
  var tabButtons = Array.prototype.slice.call(
    document.querySelectorAll('[role="tab"]')
  );

  function activateTab(tab, focusTab) {
    tabButtons.forEach(function (btn) {
      var selected = btn === tab;
      btn.setAttribute('aria-selected', selected ? 'true' : 'false');
      btn.setAttribute('tabindex', selected ? '0' : '-1');
      var panelId = btn.getAttribute('aria-controls');
      var panel = panelId ? document.getElementById(panelId) : null;
      if (panel) panel.hidden = !selected;
    });
    if (focusTab) tab.focus();
  }

  tabButtons.forEach(function (btn, idx) {
    btn.setAttribute('tabindex', btn.getAttribute('aria-selected') === 'true' ? '0' : '-1');
    btn.addEventListener('click', function () {
      activateTab(btn, false);
    });
    btn.addEventListener('keydown', function (e) {
      var nextIdx = idx;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabButtons.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabButtons.length) % tabButtons.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabButtons.length - 1;
      else return;
      e.preventDefault();
      activateTab(tabButtons[nextIdx], true);
    });
  });

  /* ------------------------------------------------------------------------
     5. Interactive M = 1..16 Crossover Explorer
     ------------------------------------------------------------------------ */
  var mNotes = {
    '1':
      'M = 1 (Batch-1 decode): glm-vx wins every op (0.59–0.77×). Even DeepGEMM\'s GEMM kernel alone—excluding ' +
      'SGLang\'s 1.2–1.4 µs quantize kernel—takes longer than glm-vx\'s full kernel (q_a+kv_a 10.34 vs 9.71 µs; ' +
      'q_b 6.80 vs 4.21 µs; wq_b 7.17 vs 4.78 µs; o_proj 8.16 vs 5.44 µs). Summing M=1 kernel savings across ' +
      'GLM-5.3\'s layers yields an estimated 1.8–2.0 ms/token if ported to SGLang (cold-L2 standalone estimate, ' +
      'not measured inside SGLang).',
    '2':
      'M = 2: glm-vx\'s dense block-FP8 matrix-vector kernels still beat quantize + DeepGEMM on all four dense ' +
      'shapes (0.71–0.95×), with f32-exact activations. On MoE, glm-vx\'s per-token path is now roughly level ' +
      'with SGLang\'s Triton fused_moe (1.05×) because each extra token re-reads expert weights.',
    '4':
      'M = 4 (MTP verify step): Crossover point. glm-vx\'s _m4 dense kernels remain ahead on q_b (0.85×) and ' +
      'wq_b (0.89×), but fall behind DeepGEMM on q_a+kv_a (1.23×: 19.1 vs 15.6 µs) and o_proj (1.18×: 13.9 vs ' +
      '11.8 µs). On MoE, the per-token path is 1.41–1.67× slower (77.4 µs with the plain-Vx down / 91.9 µs with ' +
      'the default down, vs SGLang\'s 54.9 µs). The served verify step groups the experts instead: ~220 µs/layer ' +
      'in a one-H200 12-layer proxy, the main bottleneck in issue #101.',
    '8':
      'M = 8: SGLang\'s tensor-core GEMMs amortize weights across 8 tokens and win every op here (1.55–2.33×). ' +
      'Note that glm-vx\'s batched server uses cuBLASLt (dense) and fp8_gemm_grouped_loop_m64 (MoE) at M = 8–16, ' +
      'not the decode kernels benchmarked in this harness; timing those served paths is tracked in issue #101.',
    '16':
      'M = 16: SGLang\'s DeepGEMM and Triton grouped MoE lead by 2.23–4.45× against glm-vx\'s per-token and ' +
      '4-token-slab decode kernels. Closing the batched decode gap (~3× end-to-end vs InferenceX\'s published ' +
      'SGLang numbers) requires optimizing glm-vx\'s grouped MoE and batched dense paths (issue #101 items 5–6).'
  };

  var mButtons = document.querySelectorAll('[data-m]');
  var crossoverTable = document.getElementById('crossover-table');
  var mDetailBox = document.getElementById('m-detail-box');

  function selectM(mVal) {
    mButtons.forEach(function (btn) {
      var active = btn.getAttribute('data-m') === mVal;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    if (crossoverTable) {
      crossoverTable.querySelectorAll('[data-col-m]').forEach(function (cell) {
        cell.classList.toggle('is-col-highlighted', cell.getAttribute('data-col-m') === mVal);
      });
    }

    if (mDetailBox && mNotes[mVal]) {
      var colonIdx = mNotes[mVal].indexOf(':');
      mDetailBox.innerHTML = '';
      var strong = document.createElement('strong');
      strong.textContent = mNotes[mVal].slice(0, colonIdx + 1);
      mDetailBox.appendChild(strong);
      mDetailBox.appendChild(document.createTextNode(mNotes[mVal].slice(colonIdx + 1)));
    }
  }

  mButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      selectM(btn.getAttribute('data-m'));
    });
  });
  selectM('1');

  /* ------------------------------------------------------------------------
     6. CVE Accordion Expand / Collapse All
     ------------------------------------------------------------------------ */
  var expandAllBtn = document.getElementById('cve-expand-all');
  var collapseAllBtn = document.getElementById('cve-collapse-all');
  var cveAccordion = document.getElementById('cve-accordion');

  if (expandAllBtn && cveAccordion) {
    expandAllBtn.addEventListener('click', function () {
      cveAccordion.querySelectorAll('details').forEach(function (d) {
        d.open = true;
      });
    });
  }
  if (collapseAllBtn && cveAccordion) {
    collapseAllBtn.addEventListener('click', function () {
      cveAccordion.querySelectorAll('details').forEach(function (d) {
        d.open = false;
      });
    });
  }

  /* ------------------------------------------------------------------------
     7. Copy-to-Clipboard for Command Blocks
     ------------------------------------------------------------------------ */
  document.querySelectorAll('.copy-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var targetId = btn.getAttribute('data-copy-target');
      var el = targetId ? document.getElementById(targetId) : null;
      if (!el) return;
      var text = el.textContent.trim();

      function showCopied() {
        var orig = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(function () {
          btn.textContent = orig;
        }, 1600);
      }

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(showCopied).catch(function () {});
      }
    });
  });

  /* ------------------------------------------------------------------------
     8. Lightweight Scroll-Spy for Top Navigation
     ------------------------------------------------------------------------ */
  if ('IntersectionObserver' in window && siteNav) {
    var navLinks = Array.prototype.slice.call(siteNav.querySelectorAll('a[href^="#"]'));
    var sections = navLinks
      .map(function (a) {
        return document.querySelector(a.getAttribute('href'));
      })
      .filter(Boolean);

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            var id = '#' + entry.target.id;
            navLinks.forEach(function (link) {
              if (link.getAttribute('href') === id) {
                link.setAttribute('aria-current', 'true');
              } else {
                link.removeAttribute('aria-current');
              }
            });
          }
        });
      },
      { rootMargin: '-25% 0px -65% 0px' }
    );

    sections.forEach(function (sec) {
      observer.observe(sec);
    });
  }
})();
