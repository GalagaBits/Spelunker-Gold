// plots.js: draws the plots with Plotly (https://plotly.com/javascript).
//
// plots.py calls these functions:
//   drawPlots(plots, part)    make all plots
//   showPart(part, reset)     show another part of the visit
//   moveMarker(time, values)  move the line that shows the current frame
//
// Times are Modified Julian Dates (MJD).

// Heights and widths in pixels
const PANEL_HEIGHT = 62;    // the least height of a plot
const ROW_HEIGHT = 17;      // a row with events
const LEFT = 185;           // room for the names and the numbers
const TOP = 30;             // room for Plotly's buttons
const BOTTOM = 50;          // room for the time axis

const plot = document.getElementById("plot");
const marker = document.getElementById("marker");
const values = document.getElementById("values");

let bridge = null;    // the functions in Python that we can call
let plots = null;     // what to draw, from plots.py
let part = null;      // the points of the visible part, from plots.py
let now = null;       // the time of the current frame
let connected = false;  // do we listen to the plot yet?

new QWebChannel(qt.webChannelTransport, (channel) => { bridge = channel.objects.bridge; });

const SETTINGS = {
  displaylogo: false,
  doubleClick: false,  // we do that ourselves, see listen()
  doubleClickDelay: 500,  // the most time between two clicks, in milliseconds
  // The last one would send the plot to a website.
  modeBarButtonsToRemove: ["resetScale2d", "autoScale2d", "select2d", "lasso2d", "sendChartToCloud"],
  modeBarButtonsToAdd: [{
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


// Makes the marks of one event row.
function makeRow({ name, color, spans }, height) {
  const x = [];
  const y = [];
  for (const [start, end] of spans) {
    x.push(start, end, null);  // null: don't connect it to the next one
    y.push(height, height, null);
  }
  return {
    x, y, name,
    mode: "lines+markers",
    line: { color, width: 11 },
    marker: { symbol: "line-ns", size: 11, line: { color, width: 2 } },  // a small upright line
    yaxis: "y",
    hoverinfo: "x+name",
  };
}


// Makes all plots.
function drawPlots(newPlots, newPart) {
  plots = newPlots;
  part = newPart;
  draw();
}


function draw() {
  if (plots === null) return;
  const { series, rows, bands, dark, visit } = plots;
  const text = dark ? "#efefef" : "#191919";
  const background = dark ? "#000000" : "#ffffff";
  const lines = dark ? "#262626" : "#e6e6e6";

  // Use the whole window. If there are too many plots for that, the page scrolls.
  const rowsHeight = ROW_HEIGHT * rows.length + 6;
  const height = Math.max(window.innerHeight, TOP + BOTTOM + rowsHeight + PANEL_HEIGHT * series.length);
  const inside = height - TOP - BOTTOM;
  const panelHeight = (inside - rowsHeight) / series.length;

  const traces = rows.map((row, i) => makeRow(row, rows.length - i - 0.5));
  const layout = {
    width: document.documentElement.clientWidth,
    height,
    margin: { l: LEFT, r: 12, t: TOP, b: BOTTOM },
    paper_bgcolor: background,
    plot_bgcolor: background,
    font: { family: "system-ui, sans-serif", size: 12, color: text },
    showlegend: false,
    separators: ".",  // a point for decimals, and no commas in large numbers
    hovermode: "x",
    hoverdistance: -1,  // react to the mouse everywhere, also far from a point
    dragmode: "zoom",
    uirevision: visit,  // while this stays the same, Plotly keeps the user's height scales
    shapes: bands.filter((band) => band.spans.length > 0)
      .map((band) => makeBand(band, 1 - rowsHeight / inside)),
    annotations: [],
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
    },
    yaxis: {
      domain: [1 - rowsHeight / inside, 1],
      range: [0, rows.length],
      fixedrange: true,  // can't be zoomed
      tickvals: rows.map((_, i) => rows.length - i - 0.5),
      ticktext: rows.map((row) => row.name),
      showgrid: false,
      zeroline: false,
    },
  };

  values.replaceChildren();  // remove the old ones
  series.forEach((one, i) => {
    // Plotly calls the axes y, y2, y3... y is for the event rows, so the plots start at y2.
    const top = 1 - (rowsHeight + i * panelHeight) / inside;
    layout[`yaxis${i + 2}`] = {
      domain: [top - (panelHeight - 6) / inside, top],  // 6 pixels between the plots
      range: [...one.height],  // a copy, because Plotly changes it when the user zooms
      uirevision: `${visit} ${one.name}`,
      gridcolor: lines,
      zeroline: false,
      nticks: 4,
      exponentformat: "none",
    };
    layout.annotations.push({
      text: `<b>${one.name}</b>`,
      font: { color: one.color },
      xref: "paper", yref: "paper", x: 0, y: top,
      xanchor: "left", yanchor: "top", xshift: 8 - LEFT,
      borderpad: 0, showarrow: false,
    });
    traces.push({
      ...part.lines[i],
      name: one.name,
      yaxis: `y${i + 2}`,
      mode: "lines",
      line: { color: one.color, width: 1 },
      hovertemplate: "%{y:.6~g}<extra></extra>",
    });

    const value = document.createElement("div");
    value.className = "value";
    value.style.color = one.color;
    value.style.top = `${TOP + (1 - top) * inside + 17}px`;
    values.append(value);
  });

  document.body.style.background = background;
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
  const change = { "xaxis.range": part.zoom };
  if (reset) {
    plots.series.forEach((one, i) => { change[`yaxis${i + 2}.range`] = [...one.height]; });
  }
  // The event rows are drawn first, so the numbers of our lines start after them.
  const numbers = part.lines.map((_, i) => plots.rows.length + i);
  const points = { x: part.lines.map((line) => line.x), y: part.lines.map((line) => line.y) };
  if (numbers.length > 0) Plotly.update(plot, points, change, numbers);
  else Plotly.relayout(plot, { "xaxis.range": part.zoom });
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


window.addEventListener("resize", draw);
