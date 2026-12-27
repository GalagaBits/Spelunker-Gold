// plots.js: draws the plots with Plotly (https://plotly.com/javascript).
//
// plots.py calls these functions:
//   drawPlots(plots, part)    make all plots
//   showPart(part, reset)     show another part of the visit
//   moveMarker(time, values)  move the line that shows the current frame
//
// Times are Modified Julian Dates (MJD). With several visits, the empty time between them is cut short, so
// then a place in the plot isn't the real time. See TimeScale in plots.py, and realTime() below.

// Heights and widths in pixels
const PANEL_HEIGHT = 62;    // the least height of a plot
const ROW_HEIGHT = 17;      // a row with events
const LEFT = 185;           // room for the names and the numbers
const TOP = 30;             // room for Plotly's buttons
const BOTTOM = 50;          // room for the time axis
const RIGHT = 12;
const LABEL_SIZE = 10;      // the letters of the labels in the event rows
const NAME_HEIGHT = 34;     // a name with its value, in the combined plot

// The combined plot shows every line as its distance from its own median, in σ (how much it
// usually varies). It starts with this height. Any more, and a lost star would flatten all lines.
const MOST_SIGMAS = 10;
const STEP = 1.5;           // how much one click on plus or minus zooms

const plot = document.getElementById("plot");
const marker = document.getElementById("marker");
const values = document.getElementById("values");
const buttons = document.getElementById("buttons");
const mouseTime = document.getElementById("mouseTime");

let bridge = null;    // the functions in Python that we can call
let plots = null;     // what to draw, from plots.py
let part = null;      // the points of the visible part, from plots.py
let names = [];       // the names of the lines, on the left
let now = null;       // the time of the current frame
let heights = new Map();  // the height scales that the user chose: name of the plot -> [low, high]
let connected = false;  // do we listen to the plot yet?

new QWebChannel(qt.webChannelTransport, (channel) => { bridge = channel.objects.bridge; });

const SETTINGS = {
  displaylogo: false,
  doubleClick: false,  // we do that ourselves, see listen()
  doubleClickDelay: 500,  // the most time between two clicks, in milliseconds
  // The last one would send the plot to a website.
  // Plotly's own plus and minus also change the heights, so we make our own.
  modeBarButtonsToRemove: ["resetScale2d", "autoScale2d", "select2d", "lasso2d", "sendChartToCloud",
                           "zoomIn2d", "zoomOut2d"],
  modeBarButtonsToAdd: [{
    name: "timeIn",
    title: "Zoom in on the time",
    icon: Plotly.Icons.zoom_plus,
    click: () => zoomTime(1 / 2),
  }, {
    name: "timeOut",
    title: "Zoom out",
    icon: Plotly.Icons.zoom_minus,
    click: () => zoomTime(2),
  }, {
    name: "home",
    title: "Show the whole visit",
    icon: Plotly.Icons.home,
    click: () => bridge.on_whole(),
  }],
};


// Makes one shape out of many (start, end) spans. One shape for each is much slower.
//
// A path is a drawing in letters: M moves the pen, V draws up or down, H draws sideways,
// and Z closes the shape. Upwards, 0 is the bottom of all plots, and "top" is where the
// event rows start.
function makeBand({ color, opacity, spans }, top) {
  return {
    type: "path",
    path: spans.map(([start, end]) => `M${start},0V${top}H${end}V0Z`).join(""),
    yref: "paper",
    layer: "below",  // behind the data
    opacity,
    fillcolor: color,
    line: { color, width: 1 },  // so that a very short span is still visible
  };
}


// The MJD at a place in the plot.
function realTime(place) {
  const { shown, real } = plots.scale;
  let i = 1;
  while (i < shown.length - 1 && place > shown[i]) i++;
  const share = (place - shown[i - 1]) / (shown[i] - shown[i - 1]);
  return real[i - 1] + share * (real[i] - real[i - 1]);
}


// The settings for the numbers on the time axis. "ticks" is null if Plotly can choose them itself.
function tickSettings(ticks) {
  if (ticks === null) return { "xaxis.tickmode": "auto" };
  return { "xaxis.tickmode": "array", "xaxis.tickvals": ticks.places, "xaxis.ticktext": ticks.texts };
}


// Where every event row goes. Heights count from the bottom row, in units of ROW_HEIGHT. Rows with labels are 2 high.
function placeRows(rows) {
  const units = rows.map((row) => (row.texts ? 2 : 1));
  const total = units.reduce((sum, unit) => sum + unit, 0);
  let top = total;
  const middles = units.map((unit) => { top -= unit; return top + unit / 2; });
  return { units, total, middles };
}


// Makes the marks of one event row.
function makeRow({ name, color, spans, texts, bars }, middle, units) {
  const x = [];
  const y = [];
  for (const [start, end] of spans) {
    x.push(start, bars || !texts ? end : start, null);  // null: don't connect it to the next one
    y.push(middle, middle, null);
  }
  const size = ROW_HEIGHT * units - 6;
  return {
    x, y, name,
    mode: bars ? "lines" : "lines+markers",
    line: { color, width: size },
    marker: { symbol: "line-ns", size, line: { color, width: 2 } },  // a small upright line
    yaxis: "y",
    hoverinfo: bars ? "skip" : "x+name",
  };
}


// How wide a label is, in pixels. <br> starts a new line.
const pen = document.createElement("canvas").getContext("2d");
function labelWidth(text) {
  pen.font = `${LABEL_SIZE}px system-ui, sans-serif`;
  return Math.max(...text.split("<br>").map((line) => pen.measureText(line).width)) + 6;
}


// Makes the labels of the event rows, for the part of the plot between two places. They are always inside that
// part: in the middle of a bar, or just after the start of something. A label that doesn't fit next to the others
// goes one line lower. If there is no room there either, it is left out until you zoom in.
function makeLabels([from, to]) {
  const { middles } = placeRows(plots.rows);
  const width = document.documentElement.clientWidth - LEFT - RIGHT;
  const pixels = (place) => (place - from) / (to - from) * width;
  const labels = [];
  plots.rows.forEach(({ color, spans, texts, bars }, i) => {
    if (!texts) return;
    const lines = bars ? [middles[i]] : [middles[i] + 0.5, middles[i] - 0.5];
    const taken = lines.map(() => 0);  // how far each line is full, in pixels
    spans.forEach(([start, end], k) => {
      if (end < from || start > to) return;  // not visible
      const first = Math.max(pixels(start), 0);
      const last = Math.min(pixels(end), width);
      const size = labelWidth(texts[k]);
      const wish = bars ? (first + last - size) / 2 : first + 3;
      const left = Math.max(0, Math.min(wish, width + RIGHT - size));  // it may use the empty edge
      const line = taken.findIndex((full) => left >= full);
      if (line === -1) return;
      taken[line] = left + size + 2;
      labels.push({
        text: texts[k],
        font: { color: bars ? "#ffffff" : color, size: LABEL_SIZE },
        bgcolor: bars ? color : (plots.dark ? "#000000" : "#ffffff"),  // so that nothing runs through the text
        x: from + (left + size / 2) / width * (to - from), y: lines[line], yref: "y",
        borderpad: 1, showarrow: false,
      });
    });
  });
  return labels;
}


// Makes the plus and minus buttons of one plot.
function makeButtons(number, top) {
  const group = document.createElement("div");
  group.className = "buttons";
  group.style.top = `${top + 3}px`;
  for (const [text, title, size] of [["+", "Zoom in on this plot", 1 / STEP], ["−", "Zoom out", STEP]]) {
    const button = document.createElement("button");
    button.textContent = text;
    button.title = title;
    button.onclick = () => zoomHeight(number, size);
    // Don't select the button, or the space bar would press it instead of playing.
    button.onmousedown = (event) => event.preventDefault();
    group.append(button);
  }
  return group;
}


// Makes the height scale of one plot larger or smaller. The middle of the visible data stays
// where it is on the screen, so that the line can't disappear.
function zoomHeight(number, size) {
  const axis = `yaxis${number + 2}`;
  const [low, high] = plot._fullLayout[axis].range;
  const centre = part.lines[number].centre;
  Plotly.relayout(plot, { [`${axis}.range`]: [centre + (low - centre) * size, centre + (high - centre) * size] });
}


// Shows a shorter or longer time. The middle stays where it is, and so do the height scales.
function zoomTime(size) {
  const [start, end] = plot._fullLayout.xaxis.range;
  const middle = (start + end) / 2;
  const half = (end - start) / 2 * size;
  // This also tells Python, see "plotly_relayout" in listen().
  Plotly.relayout(plot, { "xaxis.range[0]": middle - half, "xaxis.range[1]": middle + half });
}


// The name under which we remember the height scale of a plot.
function heightName(number) {
  return plots.combined ? "combined" : plots.series[number].name;
}


// The height scale that a plot has before the user changes it.
function usualHeight(number) {
  if (plots.combined) return [-MOST_SIGMAS, MOST_SIGMAS];
  return [...plots.series[number].height];  // a copy, because Plotly changes it when the user zooms
}


// Makes all plots.
function drawPlots(newPlots, newPart) {
  if (plots === null || plots.visit !== newPlots.visit) heights.clear();
  plots = newPlots;
  part = newPart;
  draw();
}


function draw() {
  if (plots === null) return;
  const { series, rows, bands, dark, visit, combined } = plots;
  const text = dark ? "#efefef" : "#191919";
  const background = dark ? "#000000" : "#ffffff";
  const lines = dark ? "#262626" : "#e6e6e6";

  // Use the whole window. If there are too many plots for that, the page scrolls.
  const { units, total, middles } = placeRows(rows);
  const rowsHeight = ROW_HEIGHT * total + 6;
  const least = combined ? Math.max(300, NAME_HEIGHT * series.length) : PANEL_HEIGHT * series.length;
  const height = Math.max(window.innerHeight, TOP + BOTTOM + rowsHeight + least);
  // Show the scrollbar only if it is needed. This comes first, because it changes the width.
  document.documentElement.style.overflowY = height > window.innerHeight ? "scroll" : "hidden";
  const inside = height - TOP - BOTTOM;
  const panels = combined ? Math.min(1, series.length) : series.length;  // how many plots
  const panelHeight = (inside - rowsHeight) / panels;

  const traces = rows.map((row, i) => makeRow(row, middles[i], units[i]));
  // Next to the mouse, Plotly writes the place in the plot. If that isn't the real time, leave it out,
  // and show our own text instead (see "mousemove").
  if (plots.scale) traces.forEach((trace) => { if (trace.hoverinfo !== "skip") trace.hoverinfo = "name"; });
  const layout = {
    width: document.documentElement.clientWidth,
    height,
    margin: { l: LEFT, r: RIGHT, t: TOP, b: BOTTOM },
    paper_bgcolor: background,
    plot_bgcolor: background,
    font: { family: "system-ui, sans-serif", size: 12, color: text },
    showlegend: false,
    separators: ".",  // a point for decimals, and no commas in large numbers
    hovermode: "x",
    hoverdistance: -1,  // react to the mouse everywhere, also far from a point
    dragmode: "zoom",
    uirevision: visit,  // while this stays the same, Plotly keeps the chosen tool, such as Pan
    shapes: bands.filter((band) => band.spans.length > 0)
      .map((band) => makeBand(band, 1 - rowsHeight / inside)),
    xaxis: {
      range: part.zoom,
      uirevision: Math.random(),  // but plots.py decides which time is visible
      title: { text: "Time (MJD)" },
      anchor: "free",  // put the time axis at the very bottom, not on a plot
      position: 0,
      showgrid: false,
      zeroline: false,
      linecolor: lines,
      exponentformat: "none",
      nticks: 8,
      hoverformat: ".7f",
      tickmode: part.ticks ? "array" : "auto",
      tickvals: part.ticks?.places,
      ticktext: part.ticks?.texts,
    },
    yaxis: {
      domain: [1 - rowsHeight / inside, 1],
      range: [0, total],
      fixedrange: true,  // can't be zoomed
      tickvals: middles,
      ticktext: rows.map((row) => row.name),
      showgrid: false,
      zeroline: false,
    },
  };

  values.replaceChildren();  // remove the old ones
  buttons.replaceChildren();
  for (let i = 0; i < panels; i++) {
    // Plotly calls the axes y, y2, y3... y is for the event rows, so the plots start at y2.
    const top = 1 - (rowsHeight + i * panelHeight) / inside;
    layout[`yaxis${i + 2}`] = {
      domain: [top - (panelHeight - 6) / inside, top],  // 6 pixels between the plots
      range: [...(heights.get(heightName(i)) ?? usualHeight(i))],
      uirevision: Math.random(),  // we remember the height scales ourselves, in "heights"
      gridcolor: lines,
      zeroline: false,
      nticks: combined ? 10 : 4,
      ticksuffix: combined ? "σ" : "",
      exponentformat: "none",
    };
    if (!combined) buttons.append(makeButtons(i, TOP + rowsHeight + i * panelHeight));
  }

  names = [];
  series.forEach((one, i) => {
    // Where the name goes: at its own plot, or below the previous name
    const top = 1 - (rowsHeight + i * (combined ? NAME_HEIGHT : panelHeight)) / inside;
    names.push({
      text: `<b>${one.name}</b>`,
      font: { color: one.color },
      xref: "paper", yref: "paper", x: 0, y: top,
      xanchor: "left", yanchor: "top", xshift: 8 - LEFT,
      borderpad: 0, showarrow: false,
    });
    traces.push({
      ...part.lines[i],
      name: one.name,
      yaxis: combined ? "y2" : `y${i + 2}`,
      mode: "lines",
      line: { color: one.color, width: 1 },
      hoverinfo: plots.scale ? "y" : "all",
      hovertemplate: combined ? `${one.name}: %{y:.2f}<extra></extra>` : `%{y:.${one.digits}~g}<extra></extra>`,
    });

    const value = document.createElement("div");
    value.className = "value";
    value.style.color = one.color;
    value.style.top = `${TOP + (1 - top) * inside + 17}px`;
    values.append(value);
  });

  layout.annotations = [...names, ...makeLabels(part.zoom)];

  document.body.className = dark ? "dark" : "";
  document.documentElement.style.colorScheme = dark ? "dark" : "light";  // the color of the scrollbar
  marker.style.background = text;
  marker.style.top = `${TOP + rowsHeight}px`;
  marker.style.height = `${inside - rowsHeight}px`;

  // react() draws the plot, or changes only what is different if there already is one.
  Plotly.react(plot, traces, layout, SETTINGS);
  listen();
  placeMarker();
}


// Shows another part of the visit. If "reset" is true, the plots also get their usual heights.
function showPart(newPart, reset) {
  part = newPart;
  if (plots === null) return;
  const change = {
    "xaxis.range": part.zoom,
    ...tickSettings(part.ticks),
    annotations: [...names, ...makeLabels(part.zoom)],
  };
  if (reset) {
    heights.clear();
    const panels = plots.combined ? Math.min(1, plots.series.length) : plots.series.length;
    for (let i = 0; i < panels; i++) change[`yaxis${i + 2}.range`] = usualHeight(i);
  }
  // The event rows are drawn first, so the numbers of our lines start after them.
  const numbers = part.lines.map((_, i) => plots.rows.length + i);
  const points = { x: part.lines.map((line) => line.x), y: part.lines.map((line) => line.y) };
  if (numbers.length > 0) Plotly.update(plot, points, change, numbers);
  else Plotly.relayout(plot, change);
}


// Moves the line that shows the current frame. This doesn't bother Plotly, so it is fast.
function moveMarker(time, texts) {
  now = time;
  texts.forEach((text, i) => { if (values.children[i]) values.children[i].textContent = text; });
  placeMarker();
}


function placeMarker() {
  if (now === null || !plot._fullLayout) return;
  const axis = plot._fullLayout.xaxis;
  const x = axis.l2p(now);  // from a time to pixels
  marker.style.display = x >= 0 && x <= axis._length ? "block" : "none";
  marker.style.transform = `translateX(${axis._offset + x}px)`;
}


// Tells Python what the user does with the plot.
function listen() {
  if (connected) return;
  connected = true;

  plot.on("plotly_relayout", (change) => {
    const start = change["xaxis.range[0]"];
    if (start !== undefined) bridge.on_zoom(start, change["xaxis.range[1]"]);
    // Remember the height scales that changed. Their names look like yaxis3.range[0].
    for (const name of Object.keys(change)) {
      const axis = name.match(/^yaxis(\d+)\.range/);
      if (axis) heights.set(heightName(axis[1] - 2), [...plot._fullLayout[`yaxis${axis[1]}`].range]);
    }
  });
  plot.on("plotly_doubleclick", () => bridge.on_whole());
  plot.on("plotly_click", ({ event }) => {
    // Use the exact place of the mouse, because not every frame is drawn.
    const axis = plot._fullLayout.xaxis;
    bridge.on_click(axis.p2l(event.clientX - plot.getBoundingClientRect().left - axis._offset));
  });
  // The line has to follow while the user drags, and after every drawing.
  plot.on("plotly_relayouting", placeMarker);
  plot.on("plotly_afterplot", placeMarker);
}


// Shows the buttons of the plot that the mouse is over, and hides the others.
// If the empty time between visits is cut short, this also shows the real time at the mouse.
document.addEventListener("mousemove", (event) => {
  if (plots === null || !plot._fullLayout) return;
  const y = event.clientY - plot.getBoundingClientRect().top;
  const time = plot._fullLayout.xaxis;
  const x = event.clientX - plot.getBoundingClientRect().left - time._offset;
  const inside = plots.scale && x >= 0 && x <= time._length;
  mouseTime.style.display = inside ? "block" : "none";
  if (inside) {
    mouseTime.textContent = realTime(time.p2l(x)).toFixed(7);
    mouseTime.style.left = `${time._offset + x}px`;
    mouseTime.style.top = `${plot._fullLayout.height - BOTTOM + 3}px`;
  }
  [...buttons.children].forEach((group, i) => {
    const axis = plot._fullLayout[`yaxis${i + 2}`];
    group.classList.toggle("show", y >= axis._offset && y <= axis._offset + axis._length);
  });
});
document.documentElement.addEventListener("mouseleave", () => {
  for (const group of buttons.children) group.classList.remove("show");
  mouseTime.style.display = "none";
});


window.addEventListener("resize", draw);
