(function () {
    'use strict';

    var root = document.documentElement;
    var assetPrefix = root.getAttribute('data-asset-prefix') || '';

    // 1. Dark / Light Theme Toggle
    (function initTheme() {
        var btn = document.getElementById('theme-toggle');
        function applyTheme(theme) {
            root.setAttribute('data-theme', theme);
            if (btn) {
                btn.setAttribute('aria-pressed', theme === 'dark' ? 'true' : 'false');
            }
        }
        var saved = null;
        try { saved = localStorage.getItem('ainews-theme'); } catch (e) {}
        if (saved === 'dark' || saved === 'light') {
            applyTheme(saved);
        } else {
            applyTheme('light');
        }
        if (btn) {
            btn.addEventListener('click', function () {
                var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
                applyTheme(next);
                try { localStorage.setItem('ainews-theme', next); } catch (e) {}
                syncChartContainers();
            });
        }
    })();

    // 2. Centralized ECharts Manager & Static SVG/Table Fallback
    var resizeTimer = null;
    function syncChartContainers() {
        var containers = document.querySelectorAll('.chart-container');
        containers.forEach(function (container) {
            var isDirect = !!(container.id && container.id.indexOf('chart-') === 0);
            var el = isDirect ? container : container.querySelector('[id^="chart-"]');
            if (!el) return;
            var instance = (window.echarts && echarts.getInstanceByDom) ? echarts.getInstanceByDom(el) : null;
            var fallback = container.querySelector('.chart-fallback');
            if (!fallback && isDirect && container.nextElementSibling && container.nextElementSibling.classList.contains('chart-fallback')) {
                fallback = container.nextElementSibling;
            }
            if (instance) {
                container.classList.remove('chart-fallback-active');
                instance.resize();
            } else if (fallback) {
                container.classList.add('chart-fallback-active');
            }
        });
    }
    window.addEventListener('load', syncChartContainers);
    if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(syncChartContainers);
    }
    window.addEventListener('resize', function () {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(syncChartContainers, 100);
    });
    if (window.ResizeObserver) {
        var chartResizeObserver = new ResizeObserver(function () {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(syncChartContainers, 80);
        });
        document.querySelectorAll('.chart-container').forEach(function (c) {
            chartResizeObserver.observe(c);
        });
    }
    setTimeout(syncChartContainers, 350);

    // 3. Interactive HW Diagram Phase / Before-After Tabs
    (function initInteractiveDiagrams() {
        document.addEventListener('click', function (ev) {
            var btn = ev.target.closest ? ev.target.closest('.diagram-tab-btn') : null;
            if (!btn) return;
            var wrap = btn.closest('.interactive-diagram');
            if (!wrap) return;
            var targetId = btn.getAttribute('data-panel');
            if (!targetId) return;

            wrap.querySelectorAll('.diagram-tab-btn').forEach(function (b) {
                var active = b === btn;
                b.classList.toggle('is-active', active);
                b.setAttribute('aria-selected', active ? 'true' : 'false');
            });
            wrap.querySelectorAll('.diagram-panel').forEach(function (panel) {
                panel.classList.toggle('is-active', panel.id === targetId);
            });
        });
    })();

    // 4. Korean Glossary Hover / Tap Tooltips for .code-term[data-tip]
    (function initTermTooltips() {
        var pop = document.createElement('div');
        pop.className = 'term-tooltip-pop';
        pop.setAttribute('role', 'tooltip');
        document.body.appendChild(pop);

        var activeEl = null;

        function positionPopover(target) {
            var rect = target.getBoundingClientRect();
            var popRect = pop.getBoundingClientRect();
            var margin = 10;
            var left = rect.left + rect.width / 2 - popRect.width / 2;
            left = Math.max(margin, Math.min(left, window.innerWidth - popRect.width - margin));
            var top = rect.top - popRect.height - 8;
            if (top < margin) {
                top = rect.bottom + 8;
            }
            pop.style.left = Math.round(left) + 'px';
            pop.style.top = Math.round(top) + 'px';
        }

        function showTip(target) {
            var tip = target.getAttribute('data-tip');
            if (!tip) return;
            activeEl = target;
            pop.textContent = tip;
            pop.classList.add('is-visible');
            positionPopover(target);
        }

        function hideTip() {
            activeEl = null;
            pop.classList.remove('is-visible');
        }

        document.querySelectorAll('.code-term[data-tip]').forEach(function (el) {
            if (!el.hasAttribute('tabindex')) el.setAttribute('tabindex', '0');
            el.addEventListener('mouseenter', function () { showTip(el); });
            el.addEventListener('mouseleave', hideTip);
            el.addEventListener('focus', function () { showTip(el); });
            el.addEventListener('blur', hideTip);
            el.addEventListener('click', function (ev) {
                ev.stopPropagation();
                if (activeEl === el && pop.classList.contains('is-visible')) {
                    hideTip();
                } else {
                    showTip(el);
                }
            });
        });

        document.addEventListener('click', function () {
            if (activeEl) hideTip();
        });
        document.addEventListener('keydown', function (ev) {
            if (ev.key === 'Escape') hideTip();
        });
        window.addEventListener('scroll', function () {
            if (activeEl) hideTip();
        }, { passive: true });
    })();

    // 5. ScrollSpy (static-TOC compatible), Mobile Jump Bar, and Reading Progress
    (function initScrollSpy() {
        var list = document.getElementById('side-nav-list');
        var mobileSelect = document.getElementById('mobile-toc-select');
        var mobilePills = document.getElementById('mobile-toc-pills');
        var sections = Array.prototype.slice.call(document.querySelectorAll('main .paper-section, main .bento-grid-wrap'));
        var items = [];

        if (list && !list.querySelector('.side-nav-link')) {
            sections.forEach(function (sec, idx) {
                var heading = sec.querySelector('h2');
                if (!heading) return;
                if (!sec.id) sec.id = sec.classList.contains('bento-grid-wrap') ? 'takeaways' : ('art' + (idx + 1));
                var num = (idx + 1 < 10 ? '0' : '') + (idx + 1);
                var titleText = heading.textContent.trim();
                var shortTitle = titleText.length > 44 ? titleText.slice(0, 44) + '…' : titleText;

                var li = document.createElement('li');
                var a = document.createElement('a');
                a.href = '#' + sec.id;
                a.className = 'side-nav-link' + (idx === 0 ? ' active' : '');
                a.setAttribute('data-target', sec.id);
                a.innerHTML = '<span class="nav-num">' + num + '</span><span class="nav-text"></span>';
                a.querySelector('.nav-text').textContent = shortTitle;
                li.appendChild(a);
                list.appendChild(li);

                if (mobileSelect) {
                    var opt = document.createElement('option');
                    opt.value = '#' + sec.id;
                    opt.textContent = num + ' · ' + shortTitle;
                    mobileSelect.appendChild(opt);
                }
                if (mobilePills) {
                    var pill = document.createElement('a');
                    pill.href = '#' + sec.id;
                    pill.className = 'mobile-pill' + (idx === 0 ? ' active' : '');
                    pill.setAttribute('data-target', sec.id);
                    pill.textContent = sec.id === 'takeaways' ? 'Sum' : num;
                    mobilePills.appendChild(pill);
                }
            });
        }

        sections.forEach(function (sec) {
            if (!sec.id) return;
            items.push({
                id: sec.id,
                el: sec,
                sideLink: list ? list.querySelector('.side-nav-link[data-target="' + sec.id + '"]') : null,
                pillLink: mobilePills ? mobilePills.querySelector('.mobile-pill[data-target="' + sec.id + '"]') : null
            });
        });

        if (mobileSelect) {
            mobileSelect.addEventListener('change', function () {
                var target = document.querySelector(mobileSelect.value);
                if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            });
        }

        function setActive(activeId) {
            items.forEach(function (item) {
                var isActive = item.id === activeId;
                if (item.sideLink) {
                    item.sideLink.classList.toggle('active', isActive);
                    if (isActive) item.sideLink.setAttribute('aria-current', 'location');
                    else item.sideLink.removeAttribute('aria-current');
                }
                if (item.pillLink) {
                    item.pillLink.classList.toggle('active', isActive);
                }
            });
            if (mobileSelect && activeId) {
                var targetVal = '#' + activeId;
                if (mobileSelect.value !== targetVal) {
                    mobileSelect.value = targetVal;
                }
            }
        }

        var bar = document.getElementById('scroll-progress');
        var sidePct = document.getElementById('side-nav-progress-pct');
        var sideFill = document.getElementById('side-nav-progress-fill');
        var backTop = document.getElementById('back-to-top');

        function onScroll() {
            var winScroll = window.scrollY || document.documentElement.scrollTop || 0;
            var docHeight = document.documentElement.scrollHeight - document.documentElement.clientHeight;
            var pct = docHeight > 0 ? Math.min(100, Math.max(0, (winScroll / docHeight) * 100)) : 0;
            var pctRound = Math.round(pct);

            if (bar) {
                bar.style.width = pct.toFixed(1) + '%';
                bar.setAttribute('aria-valuenow', String(pctRound));
            }
            if (sidePct) sidePct.textContent = pctRound + '%';
            if (sideFill) sideFill.style.width = pct.toFixed(1) + '%';
            if (backTop) backTop.classList.toggle('visible', winScroll > 420);

            if (!items.length) return;
            var activeId = items[0].id;
            var offset = 150;
            if (docHeight > 0 && winScroll >= docHeight - 40) {
                activeId = items[items.length - 1].id;
            } else {
                for (var i = 0; i < items.length; i++) {
                    var rect = items[i].el.getBoundingClientRect();
                    if (rect.top <= offset) {
                        activeId = items[i].id;
                    } else {
                        break;
                    }
                }
            }
            setActive(activeId);
        }

        window.addEventListener('scroll', onScroll, { passive: true });
        window.addEventListener('resize', onScroll, { passive: true });
        onScroll();

        if (backTop) {
            backTop.addEventListener('click', function () {
                window.scrollTo({ top: 0, behavior: 'smooth' });
            });
        }
    })();

    // 6. Daily Archive Selector enhancement (works on GitHub Pages and local file://)
    (function initArchiveSelector() {
        var select = document.getElementById('archive-date-select');
        if (!select) return;
        var currentIso = select.getAttribute('data-current-date') || '';
        var manifest = window.AINEWS_ARCHIVE;

        function resolveHref(entry) {
            if (!entry) return '';
            if (manifest && manifest.latest && entry.date === manifest.latest) {
                return assetPrefix + 'index.html';
            }
            if (entry.html) {
                return assetPrefix + entry.html;
            }
            return assetPrefix + 'archive.html?date=' + encodeURIComponent(entry.date);
        }

        if (manifest && Array.isArray(manifest.dates) && manifest.dates.length) {
            var ordered = manifest.dates.slice().sort(function (a, b) {
                return a.date < b.date ? 1 : (a.date > b.date ? -1 : 0);
            });
            select.innerHTML = '';
            ordered.forEach(function (entry) {
                var opt = document.createElement('option');
                opt.value = resolveHref(entry);
                opt.setAttribute('data-date', entry.date);
                opt.textContent = entry.label || entry.date;
                if (entry.date === currentIso) opt.selected = true;
                select.appendChild(opt);
            });
        }

        select.addEventListener('change', function () {
            if (select.value) {
                window.location.href = select.value;
            }
        });
    })();

    // 7. Click-to-Zoom Lightbox for Annotated 3D Cutaway Diagrams
    (function initImageLightbox() {
        var zoomImgs = document.querySelectorAll('.hw-3d-img[data-zoomable="true"], .hw-3d-img');
        if (!zoomImgs.length) return;

        var modal = document.createElement('div');
        modal.className = 'img-lightbox';
        modal.setAttribute('role', 'dialog');
        modal.setAttribute('aria-modal', 'true');
        modal.setAttribute('aria-label', 'Expanded technical diagram');
        modal.innerHTML =
            '<div class="img-lightbox-inner">' +
            '<button type="button" class="img-lightbox-close" aria-label="Close diagram">×</button>' +
            '<img class="img-lightbox-img" src="" alt="">' +
            '<div class="img-lightbox-caption"></div>' +
            '</div>';
        document.body.appendChild(modal);

        var modalImg = modal.querySelector('.img-lightbox-img');
        var modalCap = modal.querySelector('.img-lightbox-caption');
        var closeBtn = modal.querySelector('.img-lightbox-close');

        function closeModal() {
            modal.classList.remove('is-open');
            document.body.style.overflow = '';
        }

        function openModal(img) {
            modalImg.src = img.currentSrc || img.src;
            modalImg.alt = img.alt || 'Expanded hardware diagram';
            modalCap.textContent = img.alt || '';
            modal.classList.add('is-open');
            document.body.style.overflow = 'hidden';
            closeBtn.focus();
        }

        zoomImgs.forEach(function (img) {
            img.addEventListener('click', function () { openModal(img); });
            img.addEventListener('keydown', function (ev) {
                if (ev.key === 'Enter' || ev.key === ' ') {
                    ev.preventDefault();
                    openModal(img);
                }
            });
            if (!img.hasAttribute('tabindex')) img.setAttribute('tabindex', '0');
            if (!img.hasAttribute('role')) img.setAttribute('role', 'button');
        });

        closeBtn.addEventListener('click', closeModal);
        modal.addEventListener('click', function (ev) {
            if (ev.target === modal) closeModal();
        });
        document.addEventListener('keydown', function (ev) {
            if (ev.key === 'Escape' && modal.classList.contains('is-open')) {
                closeModal();
            }
        });
    })();
})();
