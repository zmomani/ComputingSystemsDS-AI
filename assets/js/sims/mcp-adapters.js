/* Why a standard: N applications × M data sources as custom adapters, against N + M implementations of one protocol. */
Sims.register('mcp-adapters', {
  title: 'Why a standard? N × M adapters vs N + M with MCP',
  kind: 'Model Context Protocol · Week 11',
  short: 'Choose how many AI applications and data sources there are, then switch between custom adapters and MCP and count the integrations.',
  mount(root, H) {
    const L = H.layout(root, { legend: true });
    const APPS = ['Chat assistant', 'IDE assistant', 'Research agent', 'Help-desk bot', 'Report writer', 'Voice assistant'];
    const SRCS = ['Files', 'Database', 'GitHub', 'Slack', 'Email', 'Calendar', 'Web search', 'Drive'];
    let n = 3, m = 4, mcp = false;
    const cv = H.canvas(760, 440); L.stage.appendChild(cv); const ctx = cv.ctx;
    const BW = 150, BH = 30, AX = 20, SX = 760 - 20 - BW, HX = 380;

    function ys(count) {
      const gap = Math.min(48, 340 / count), top = 240 - (gap * (count - 1)) / 2;
      return Array.from({ length: count }, (_, i) => top + i * gap);
    }
    function box(x, y, label, color) {
      const T = H.theme();
      H.rect(ctx, x, y - BH / 2, BW, BH, { fill: H.hexA(color, .16), stroke: color, r: 7, lw: 1.4 });
      H.text(ctx, label, x + BW / 2, y + 4, { align: 'center', size: 12, weight: 600, color: T.text });
    }
    function line(x1, y1, x2, y2, color, lw) {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.restore();
    }

    function draw() {
      const T = H.theme(); H.clear(cv);
      const ay = ys(n), sy = ys(m), custom = n * m, std = n + m;
      H.text(ctx, 'AI applications (hosts)', AX + BW / 2, 26, { align: 'center', size: 12, weight: 700, color: T.accent });
      H.text(ctx, 'Tools and data sources', SX + BW / 2, 26, { align: 'center', size: 12, weight: 700, color: T.green });
      if (!mcp) {
        ay.forEach(a => sy.forEach(s => line(AX + BW, a, SX, s, H.hexA(T.red, .75), 1.3)));
        H.text(ctx, `${n} × ${m} = ${custom} custom adapters`, HX, 26, { align: 'center', size: 13, weight: 700, color: T.red });
      } else {
        const hy = 240, hh = Math.max(120, Math.min(340, Math.max(n, m) * 44));
        ay.forEach(a => line(AX + BW, a, HX - 46, Math.max(hy - hh / 2 + 12, Math.min(hy + hh / 2 - 12, a)), T.accent, 1.8));
        sy.forEach(s => line(HX + 46, Math.max(hy - hh / 2 + 12, Math.min(hy + hh / 2 - 12, s)), SX, s, T.green, 1.8));
        H.rect(ctx, HX - 46, hy - hh / 2, 92, hh, { fill: H.hexA(T.accent2, .18), stroke: T.accent2, r: 10, lw: 1.8 });
        H.text(ctx, 'MCP', HX, hy - 2, { align: 'center', size: 17, weight: 700, color: T.text });
        H.text(ctx, 'one protocol', HX, hy + 16, { align: 'center', size: 10, color: T.muted });
        H.text(ctx, `${n} + ${m} = ${std} implementations`, HX, 26, { align: 'center', size: 13, weight: 700, color: T.accent2 });
        H.text(ctx, 'client side', (AX + BW + HX - 46) / 2, 52, { align: 'center', size: 10, color: T.accent });
        H.text(ctx, 'server side', (HX + 46 + SX) / 2, 52, { align: 'center', size: 10, color: T.green });
      }
      ay.forEach((y, i) => box(AX, y, APPS[i], T.accent));
      sy.forEach((y, i) => box(SX, y, SRCS[i], T.green));

      const saved = custom - std;
      const rule = '<b>Rule.</b> Without a standard, every application needs its own adapter for every source: <i>N</i> × <i>M</i>. With MCP, each application implements the client side once and each source implements the server side once: <i>N</i> + <i>M</i>.';
      const sub = `<b>Substitute</b> <i>N</i> = ${n}, <i>M</i> = ${m}: custom adapters = ${n} × ${m} = <b>${custom}</b>; with MCP = ${n} + ${m} = <b>${std}</b>.`;
      const verdict = saved > 0 ? `MCP saves ${custom} − ${std} = <b>${saved}</b> integrations, and the gap widens as either side grows.`
        : saved === 0 ? 'At this size the two counts are equal. Add one more application or source and the custom count pulls ahead.'
          : `At this very small size the standard costs ${-saved} more than a direct adapter. A standard pays off once several applications share several sources.`;
      const next = mcp ? 'Adding one more source now adds <b>one</b> server, and every application can use it at once.'
        : `Adding one more source now means writing <b>${n}</b> new adapter${n === 1 ? '' : 's'}, one per application.`;
      L.explain(`<p>${rule}</p><p>${sub}</p><p>${verdict}</p><p>${next}</p>`, mcp ? 'With MCP' : 'Without a standard');
      toggle.textContent = mcp ? 'Show custom adapters' : 'Show with MCP';
    }

    L.range('AI applications N', 1, 6, 1, n, v => { n = v; draw(); });
    L.range('data sources M', 1, 8, 1, m, v => { m = v; draw(); });
    const toggle = L.button('Show with MCP', () => { mcp = !mcp; draw(); });
    L.setLegend([[H.theme().red, 'custom adapter (one per pair)'], [H.theme().accent, 'MCP client (one per application)'], [H.theme().green, 'MCP server (one per source)']]);
    L.setNotes('<p>Ask students to predict the count before moving a slider. Then set <i>N</i> = 1, <i>M</i> = 1 to show that a standard is not free: its value comes from sharing. The count here is of integrations to write and maintain. At run time a host still opens one client connection per server it uses, which is the 1:1 rule in the architecture section.</p>');
    draw();
    const onTheme = () => draw(); document.addEventListener('cs-theme', onTheme);
    return { destroy() { document.removeEventListener('cs-theme', onTheme); } };
  }
});
