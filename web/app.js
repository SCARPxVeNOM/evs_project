/* ==========================================================================
   Rainwater Harvesting Advisor - browser client

   Vanilla JS, no build step. Talks to the FastAPI service on the same origin:
   /api/parameters and /api/hoblis to build the form, /api/location for the site
   card, /api/model for the classifier panel, /api/recommend for the report.

   Leaflet is loaded from a CDN. If it is unavailable the map hides itself and
   the hobli dropdown takes over, so the tool still works offline.
   ========================================================================== */

(function () {
  "use strict";

  const state = {
    lat: null,
    lon: null,
    params: null,
    hoblis: [],
    model: null,
    map: null,
    marker: null,
    lastReport: null,
    unit: "sqft",
  };

  const $ = (id) => document.getElementById(id);

  /* ----------------------------------------------------------- formatting */

  const num = (v, digits = 0) =>
    Number(v).toLocaleString("en-IN", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });

  const kl = (litres) => num(litres / 1000, litres < 10000 ? 1 : 0);
  const rupees = (v) => (v < 0 ? "−₹" + num(Math.round(-v)) : "₹" + num(Math.round(v)));
  const pct = (fraction) => num(fraction * 100, 0) + "%";

  const words = (s) =>
    String(s || "")
      .replace(/_/g, " ")
      .replace(/\b([a-z])/g, (m) => m.toUpperCase());

  const esc = (s) =>
    String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[c]));

  /* ------------------------------------------------------------- fetching */

  async function getJSON(url, options) {
    const response = await fetch(url, options);
    let body = null;
    try {
      body = await response.json();
    } catch (err) {
      body = null;
    }
    if (!response.ok) {
      const detail = body && body.detail;
      throw new Error(
        typeof detail === "string"
          ? detail
          : Array.isArray(detail) && detail.length
          ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
          : "Request failed with status " + response.status
      );
    }
    return body;
  }

  const postJSON = (url, payload) =>
    getJSON(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

  /* ----------------------------------------------------------------- form */

  function fillSelect(el, values, labels) {
    el.innerHTML = values
      .map(
        (v) =>
          '<option value="' +
          esc(v) +
          '">' +
          esc(labels && labels[v] ? labels[v] : words(v)) +
          "</option>"
      )
      .join("");
  }

  function buildForm(params) {
    fillSelect($("roof_type"), params.roof_types, {
      rcc_flat: "RCC flat slab",
      rcc_sloped: "RCC sloped slab",
      tiled: "Mangalore tile",
      gi_metal_sheet: "GI / metal sheet",
      asbestos_sheet: "Asbestos sheet",
    });
    $("roof_type").value = params.defaults.roof_type;

    fillSelect($("open_area_type"), params.open_area_types, {
      paved_concrete: "Concrete paving",
      paved_block: "Paver blocks",
      gravel: "Gravel",
      bare_soil: "Bare soil",
      lawn_garden: "Lawn or garden",
    });
    $("open_area_type").value = params.defaults.open_area_type;

    fillSelect($("house_type"), params.house_types, { independent: "Independent house", apartment: "Apartment", villa: "Villa", row_house: "Row house" });
    fillSelect($("water_source"), params.water_sources, {
      cauvery: "Cauvery piped supply",
      borewell: "Borewell",
      tanker: "Tanker water",
      cauvery_and_borewell: "Cauvery + borewell",
    });
    fillSelect($("engine"), params.engine_modes, {
      auto: "Recommended: rules, cross-checked by the model",
      rules: "Rules only",
      ml: "Trained model",
    });

    $("daily_use_lpcd").placeholder = params.defaults.lpcd + " (standard)";
    $("storage_design_days").placeholder = params.defaults.storage_design_days;
    $("meta-year").textContent = params.price_base_year;
  }

  function buildHobliOptions(hoblis) {
    const grouped = {};
    hoblis.forEach((h) => {
      (grouped[h.taluk] = grouped[h.taluk] || []).push(h);
    });
    const select = $("hobli");
    select.innerHTML =
      '<option value="">&mdash; select a hobli &mdash;</option>' +
      Object.keys(grouped)
        .sort()
        .map(
          (taluk) =>
            '<optgroup label="' +
            esc(taluk) +
            '">' +
            grouped[taluk]
              .map(
                (h) =>
                  '<option value="' + esc(h.hobli) + '">' + esc(h.hobli) + "</option>"
              )
              .join("") +
            "</optgroup>"
        )
        .join("");
  }

  /* ------------------------------------------------------------------ map */

  function initMap(hoblis, box) {
    if (typeof L === "undefined") {
      $("map-shell").classList.add("no-map");
      return;
    }
    const map = L.map("map", { zoomControl: true, scrollWheelZoom: false }).setView(
      [12.9716, 77.5946],
      10
    );
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);

    L.rectangle(
      [
        [box.min_lat, box.min_lon],
        [box.max_lat, box.max_lon],
      ],
      { color: "#176b7a", weight: 1, dashArray: "4 4", fill: false, interactive: false }
    ).addTo(map);

    hoblis.forEach((h) => {
      L.circleMarker([h.lat, h.lon], {
        radius: 4,
        color: "#0c3f4a",
        weight: 1,
        fillColor: "#8fd0d4",
        fillOpacity: 0.85,
      })
        .addTo(map)
        .bindTooltip(
          h.hobli + " · " + h.annual_rainfall_mm + " mm/yr",
          { direction: "top" }
        )
        .on("click", (event) => {
          setPin(h.lat, h.lon);
          L.DomEvent.stopPropagation(event);
        });
    });

    map.on("click", (event) => setPin(event.latlng.lat, event.latlng.lng));
    state.map = map;
  }

  function setPin(lat, lon) {
    state.lat = Number(lat.toFixed(5));
    state.lon = Number(lon.toFixed(5));
    $("hobli").value = "";
    $("pin-coords").textContent = state.lat.toFixed(4) + ", " + state.lon.toFixed(4);
    $("pin-hint").textContent = "pin set";

    if (state.map) {
      if (state.marker) {
        state.marker.setLatLng([lat, lon]);
      } else {
        state.marker = L.marker([lat, lon], { draggable: true }).addTo(state.map);
        state.marker.on("dragend", (event) => {
          const p = event.target.getLatLng();
          setPin(p.lat, p.lng);
        });
      }
    }
    loadSite();
  }

  /* ------------------------------------------------------------ site card */

  function locationQuery() {
    if (state.lat != null && state.lon != null) {
      return "lat=" + state.lat + "&lon=" + state.lon;
    }
    const hobli = $("hobli").value;
    return hobli ? "hobli=" + encodeURIComponent(hobli) : null;
  }

  async function loadSite() {
    const query = locationQuery();
    const card = $("site-card");
    if (!query) {
      card.hidden = true;
      return;
    }
    try {
      const site = await getJSON("/api/location?" + query);
      $("site-name").textContent = site.hobli + " · " + site.taluk;
      $("site-rain").textContent =
        site.annual_rainfall_mm + " mm/yr over " + site.annual_rainy_days + " days" +
        (site.rainfall_data_grade === "ksndmc_taluk_normal" ? " (taluk gauge)" : "");
      $("site-soil").textContent =
        words(site.soil_type) + " · " + site.infiltration_mm_per_hr + " mm/hr";
      $("site-gw").textContent = site.gw_depth_m + " m below ground";
      $("site-cat").textContent = words(site.gw_category);
      $("site-zone").textContent = site.bbmp_zone
        ? site.bbmp_zone + " · " + num(site.population_density_per_km2) + "/km²"
        : "outside BBMP";
      card.hidden = false;
    } catch (err) {
      $("site-name").textContent = "Location not covered";
      $("site-rain").textContent = err.message;
      ["site-soil", "site-gw", "site-cat", "site-zone"].forEach((id) => {
        $(id).textContent = "—";
      });
      card.hidden = false;
    }
  }

  /* ------------------------------------------------------------- payload */

  function numberOrNull(id) {
    const raw = $(id).value.trim();
    if (raw === "") return null;
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
  }

  /* Areas are entered in sq ft by default - how Bengaluru measures a house - and
     converted to m2 only when the request is built. */
  const SQFT_PER_M2 = 10.7639;
  const AREA_IDS = ["roof_area_m2", "open_area_m2", "plot_area_m2"];
  const toM2 = (v) => (state.unit === "sqft" ? v / SQFT_PER_M2 : v);
  const fromM2 = (v) => (state.unit === "sqft" ? v * SQFT_PER_M2 : v);

  function areaM2(id) {
    const v = numberOrNull(id);
    return v == null ? null : toM2(v);
  }

  function showArea(id, m2) {
    const v = fromM2(m2);
    $(id).value = state.unit === "sqft" ? String(Math.round(v)) : String(Math.round(v * 10) / 10);
  }

  function updateConversion() {
    const v = numberOrNull("roof_area_m2");
    $("roof-conv").textContent =
      v == null
        ? ""
        : state.unit === "sqft"
        ? "≈ " + num(v / SQFT_PER_M2, 0) + " m²"
        : "≈ " + num(v * SQFT_PER_M2, 0) + " sq ft";
  }

  function setUnit(unit) {
    if (unit === state.unit) return;
    const current = {};
    AREA_IDS.forEach((id) => { current[id] = areaM2(id); });
    state.unit = unit;
    AREA_IDS.forEach((id) => { if (current[id] != null) showArea(id, current[id]); });
    document.querySelectorAll(".area-unit").forEach((el) => {
      el.textContent = unit === "sqft" ? "sq ft" : "m²";
    });
    document.querySelectorAll("#unit-switch button").forEach((b) => {
      const on = b.dataset.unit === unit;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
    updateConversion();
  }

  function buildPayload() {
    const payload = {
      roof_area_m2: areaM2("roof_area_m2"),
      roof_type: $("roof_type").value,
      open_area_m2: areaM2("open_area_m2") || 0,
      open_area_type: $("open_area_type").value,
      household_size: numberOrNull("household_size"),
      house_type: $("house_type").value,
      water_source: $("water_source").value,
      has_borewell: $("has_borewell").checked,
      existing_storage_litres: numberOrNull("existing_storage_litres") || 0,
      slope_pct: numberOrNull("slope_pct") || 0,
      new_building: $("new_building").checked,
      engine: $("engine").value,
    };

    const optional = {
      daily_use_lpcd: numberOrNull("daily_use_lpcd"),
      plot_area_m2: areaM2("plot_area_m2"),
      storage_design_days: numberOrNull("storage_design_days"),
    };
    Object.keys(optional).forEach((key) => {
      if (optional[key] != null) payload[key] = optional[key];
    });

    if (state.lat != null && state.lon != null) {
      payload.lat = state.lat;
      payload.lon = state.lon;
    } else if ($("hobli").value) {
      payload.hobli = $("hobli").value;
    }
    return payload;
  }

  /* --------------------------------------------------------------- charts */

  function balanceChart(monthly) {
    const W = 760;
    const H = 280;
    const M = { top: 14, right: 14, bottom: 30, left: 54 };
    const plotW = W - M.left - M.right;
    const plotH = H - M.top - M.bottom;

    const peak = Math.max(
      1,
      ...monthly.map((m) =>
        Math.max(m.harvest_litres, m.demand_litres, m.closing_storage_litres)
      )
    );
    const step = plotW / monthly.length;
    const barW = Math.min(16, step / 3.2);
    const y = (value) => M.top + plotH - (value / peak) * plotH;

    const gridlines = [0, 0.25, 0.5, 0.75, 1]
      .map((f) => {
        const value = peak * f;
        const yy = y(value);
        return (
          '<line x1="' + M.left + '" y1="' + yy + '" x2="' + (W - M.right) + '" y2="' + yy +
          '" stroke="' + (f === 0 ? "#b9b1a0" : "#e3ddcf") + '" stroke-width="1"/>' +
          '<text x="' + (M.left - 8) + '" y="' + (yy + 3.5) +
          '" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9" fill="#7b8d94">' +
          kl(value) + "</text>"
        );
      })
      .join("");

    const bars = monthly
      .map((m, i) => {
        const centre = M.left + step * i + step / 2;
        const hx = centre - barW - 1.5;
        const dx = centre + 1.5;
        const hy = y(m.harvest_litres);
        const dy = y(m.demand_litres);
        const base = y(0);
        return (
          '<rect x="' + hx + '" y="' + hy + '" width="' + barW + '" height="' +
          Math.max(0, base - hy) + '" fill="#176b7a"><title>' +
          esc(m.month_name) + " harvest " + num(m.harvest_litres) + " L</title></rect>" +
          '<rect x="' + dx + '" y="' + dy + '" width="' + barW + '" height="' +
          Math.max(0, base - dy) + '" fill="#d9bca9" stroke="#a9522f" stroke-width="0.75"><title>' +
          esc(m.month_name) + " demand " + num(m.demand_litres) + " L</title></rect>" +
          '<text x="' + centre + '" y="' + (H - 10) +
          '" text-anchor="middle" font-family="IBM Plex Mono, monospace" font-size="9" fill="#465c66">' +
          esc(m.month_name) + "</text>"
        );
      })
      .join("");

    const points = monthly
      .map((m, i) => M.left + step * i + step / 2 + "," + y(m.closing_storage_litres))
      .join(" ");

    const dots = monthly
      .map(
        (m, i) =>
          '<circle cx="' + (M.left + step * i + step / 2) + '" cy="' +
          y(m.closing_storage_litres) + '" r="2.6" fill="#9a6c12"><title>' +
          esc(m.month_name) + " in store " + num(m.closing_storage_litres) + " L</title></circle>"
      )
      .join("");

    return (
      '<div class="chart-shell"><svg viewBox="0 0 ' + W + " " + H +
      '" role="img" aria-label="Monthly harvest, demand and stored water">' +
      gridlines +
      bars +
      '<polyline points="' + points +
      '" fill="none" stroke="#9a6c12" stroke-width="2" stroke-linejoin="round"/>' +
      dots +
      "</svg>" +
      '<div class="legend">' +
      '<span><i style="background:#176b7a"></i> Harvest</span>' +
      '<span><i style="background:#d9bca9;border:1px solid #a9522f"></i> Non-potable demand</span>' +
      '<span><i class="line"></i> Water left in store at month end</span>' +
      '<span style="margin-left:auto">kilolitres</span>' +
      "</div></div>"
    );
  }

  /* -------------------------------------------------------------- report */

  function tile(key, value, sub, tone) {
    return (
      '<div class="tile' + (tone ? " " + tone : "") + '"><span class="k">' + esc(key) +
      '</span><span class="v">' + value + '</span><span class="s">' + esc(sub) + "</span></div>"
    );
  }

  function sectionTitle(idx, heading, aside) {
    return (
      '<div class="section-title"><span class="idx">' + idx + "</span><h3>" + esc(heading) +
      "</h3>" + (aside ? '<span class="aside">' + esc(aside) + "</span>" : "") + "</div>"
    );
  }

  function specList(heading, why, rows) {
    return (
      '<div class="spec"><h4>' + esc(heading) + "</h4>" +
      (why ? '<p class="why">' + esc(why) + "</p>" : "") +
      "<dl>" +
      rows
        .map((r) => "<dt>" + esc(r[0]) + "</dt><dd>" + r[1] + "</dd>")
        .join("") +
      "</dl></div>"
    );
  }

  function renderHeadline(d) {
    const rec = d.recommendation;
    const balance = d.water_balance;
    const savings = d.savings;
    const harvest = d.harvest_potential;

    const tiles = [
      tile(
        "Annual harvest",
        kl(harvest.annual_roof_harvest_litres) + " <small>kL</small>",
        "from " + harvest.annual_rainfall_mm + " mm of rain"
      ),
      tile(
        "Demand met",
        num(d.risk_assessment && balance.tank_capacity_litres ? d.risk_assessment.reliability_pct.mean : balance.reliability_pct, 0) + " <small>%</small>",
        d.risk_assessment && balance.tank_capacity_litres
          ? "typical year, simulated day by day"
          : balance.months_fully_met + " of 12 months met in full",
        (d.risk_assessment && balance.tank_capacity_litres ? d.risk_assessment.reliability_pct.mean : balance.reliability_pct) >= 50 ? "good" : null
      ),
      tile(
        "Capital cost",
        d.cost.total_capital_cost_inr ? rupees(d.cost.total_capital_cost_inr) : "—",
        d.cost.total_capital_cost_inr
          ? rupees(d.cost.indicative_range_inr[0]) + " to " + rupees(d.cost.indicative_range_inr[1])
          : "nothing to build"
      ),
    ];

    if (savings) {
      tiles.push(
        tile(
          "Net saving",
          rupees(savings.annual_net_saving_inr) + " <small>/yr</small>",
          savings.pays_back_within_life
            ? "pays back in " + savings.payback_years + " years"
            : "does not pay back in " + savings.structure_life_years + " years",
          savings.annual_net_saving_inr > 0 ? "good" : "warn"
        ),
        tile(
          "Returned to the ground",
          kl(balance.annual_recharge_litres) + " <small>kL</small>",
          "aquifer is " + words(d.site.gw_category).toLowerCase()
        )
      );
    }

    return (
      '<section class="block"><div class="verdict">' +
      '<span class="pill' + (rec.label === "not_recommended" ? " warn" : "") + '">Recommended</span>' +
      '<h3 class="structure" style="margin-top:10px">' + esc(rec.title) + "</h3>" +
      '<p class="confidence">confidence ' + pct(rec.confidence) +
      " · decided by " + esc(d.meta.engine_used === "ml" ? "trained classifier" : "rule engine") +
      " · scores storage " + rec.scores.storage + " / pit " + rec.scores.recharge_pit +
      " / borewell " + rec.scores.borewell_recharge + "</p>" +
      '<ul class="summary">' +
      d.summary.map((s) => "<li>" + esc(s) + "</li>").join("") +
      "</ul></div>" +
      '<div class="tiles">' + tiles.join("") + "</div></section>"
    );
  }

  function renderWhy(d) {
    const rec = d.recommendation;
    const rejected = rec.rejected_options.length
      ? '<div class="rejected">' +
        sectionTitle("", "Options not taken", "") +
        '<ul class="reasons">' +
        rec.rejected_options
          .map(
            (r) =>
              '<li><span class="opt">' + esc(r.title) + "</span> &mdash; " + esc(r.why) + "</li>"
          )
          .join("") +
        "</ul></div>"
      : "";

    return (
      '<section class="block">' +
      sectionTitle("01", "Why this structure", rec.reasons.length + " factors") +
      '<ul class="reasons">' +
      rec.reasons.map((r) => "<li>" + esc(r) + "</li>").join("") +
      "</ul>" +
      rejected +
      "</section>"
    );
  }

  function renderSpecs(d) {
    const s = d.sizing;
    const cards = [];

    if (s.storage) {
      cards.push(
        specList(
          "Storage: " + num(s.storage.recommended_litres) + " litres",
          s.storage.material + " — " + s.storage.basis,
          [
            ["Recommended capacity", num(s.storage.recommended_litres) + " L"],
            ["Volume", s.storage.recommended_m3 + " m³"],
            [
              "To be built",
              s.storage.additional_litres
                ? num(s.storage.additional_litres) + " L"
                : "nothing — the existing sump suffices",
            ],
            ["Dry-spell cover", s.storage.design_days + " days"],
            ["Demand over that spell", num(s.storage.demand_based_litres) + " L"],
            ["Wettest month can deliver", num(s.storage.peak_month_harvest_litres) + " L"],
            [
              "Statutory minimum",
              s.storage.byelaw_minimum_litres
                ? num(s.storage.byelaw_minimum_litres) + " L"
                : "not applicable",
            ],
          ]
        )
      );
    }

    if (s.recharge_pit) {
      const p = s.recharge_pit;
      cards.push(
        specList(
          p.pits + " recharge pit" + (p.pits > 1 ? "s" : ""),
          p.reason,
          [
            ["Each pit", p.diameter_m + " m dia × " + p.depth_m + " m deep"],
            ["Total excavation", p.total_gross_volume_m3 + " m³"],
            ["Holds in the media voids", num(p.effective_storage_litres) + " L"],
            ["Design-storm runoff to take", num(p.design_storm_runoff_litres) + " L"],
            ["Soaks away during the storm", num(p.infiltration_during_storm_litres) + " L"],
            ["Empties in", p.drain_down_hours + " hours"],
            ["Recharge per year", kl(p.annual_recharge_litres) + " kL"],
          ]
        )
      );
    }

    if (s.borewell_recharge) {
      const b = s.borewell_recharge;
      cards.push(
        specList(
          b.units + " borewell recharge unit" + (b.units > 1 ? "s" : ""),
          b.reason,
          [
            ["Filter chamber", b.chamber_diameter_m + " m dia × " + b.chamber_depth_m + " m deep"],
            ["Settling time", b.retention_minutes + " minutes of design storm"],
            ["Volume needed", b.required_volume_m3 + " m³"],
            ["Volume provided", b.provided_volume_m3 + " m³"],
            ["Recharge per year", kl(b.annual_recharge_litres) + " kL"],
          ]
        )
      );
    }

    if (!cards.length) return "";

    return (
      '<section class="block">' +
      sectionTitle("02", "What to build", "sizes from the design storm and the dry spell") +
      '<div class="two-col">' + cards.join("") + "</div></section>"
    );
  }

  function renderBalance(d) {
    const b = d.water_balance;
    const rain = d.site.monthly_rainfall;

    const rows = b.monthly
      .map((m, i) => {
        const r = rain[i] || {};
        return (
          "<tr><td>" + esc(m.month_name) + "</td>" +
          '<td class="n">' + num(r.rainfall_mm || 0, 1) + "</td>" +
          '<td class="n">' + num(m.harvest_litres) + "</td>" +
          '<td class="n">' + num(m.demand_litres) + "</td>" +
          '<td class="n">' + num(m.supplied_litres) + "</td>" +
          '<td class="n">' + num(m.deficit_litres) + "</td>" +
          '<td class="n">' + num(m.overflow_litres) + "</td>" +
          '<td class="n">' + num(m.closing_storage_litres) + "</td></tr>"
        );
      })
      .join("");

    return (
      '<section class="block">' +
      sectionTitle("03", "Supply against demand", "monthly balance, settled year") +
      balanceChart(b.monthly) +
      '<div class="table-wrap" style="margin-top:18px"><table class="data">' +
      "<caption>All volumes in litres</caption>" +
      "<thead><tr><th>Month</th><th class='n'>Rain mm</th><th class='n'>Harvest</th>" +
      "<th class='n'>Demand</th><th class='n'>Supplied</th><th class='n'>Shortfall</th>" +
      "<th class='n'>Overflow</th><th class='n'>In store</th></tr></thead>" +
      "<tbody>" + rows + "</tbody>" +
      "<tfoot><tr><td>Year</td><td class='n'>" + num(d.harvest_potential.annual_rainfall_mm, 1) +
      "</td><td class='n'>" + num(b.annual_harvest_litres) + "</td><td class='n'>" +
      num(b.annual_non_potable_demand_litres) + "</td><td class='n'>" +
      num(b.annual_supplied_litres) + "</td><td class='n'>" + num(b.annual_deficit_litres) +
      "</td><td class='n'>" + num(b.annual_overflow_litres) + "</td><td class='n'>—</td></tr></tfoot>" +
      "</table></div>" +
      '<div class="callout info">Rainwater covers <strong>' + num(b.reliability_pct, 1) +
      "%</strong> of the household's non-potable demand over the year. The rest still has to come " +
      "from the existing supply, and the shortfall falls in the dry months from January to May.</div>" +
      "</section>"
    );
  }

  /**
   * What the recommended system does in a weak monsoon. Shown as a comparison
   * against the normal year rather than on its own, because the number only
   * means something next to the headline figure it qualifies.
   */
  function renderDryYear(d) {
    const dy = d.dry_year_outlook;
    if (!dy) return "";

    const rows = dy.monthly
      .map(
        (m) =>
          "<tr><td>" + esc(m.month_name) + "</td>" +
          '<td class="n">' + num(m.rainfall_mm, 1) + "</td>" +
          '<td class="n">' + pct(m.ratio_to_normal) + "</td>" +
          '<td class="n">' + num(m.harvest_litres) + "</td>" +
          '<td class="n">' + num(m.supplied_litres) + "</td>" +
          '<td class="n">' + num(m.deficit_litres) + "</td></tr>"
      )
      .join("");

    const drop = dy.reliability_drop_pct_points;
    const tone = drop >= 20 ? "bad" : drop >= 10 ? "info" : "ok";
    const p = dy.annual_percentiles_mm;

    return (
      '<section class="block">' +
      sectionTitle("04", "If the monsoon is weak", "same system, drier year") +
      '<div class="callout ' + tone + '"><strong>In a dry year this system covers ' +
      num(dy.reliability_pct, 0) + "% of non-potable demand instead of " +
      num(dy.reliability_pct_normal_year, 0) + "%</strong> — a fall of " +
      num(drop, 0) + " percentage points, with " + dy.months_fully_met +
      " of 12 months met in full rather than " + dy.months_fully_met_normal_year +
      ". " + esc(dy.note) + "</div>" +
      '<div class="table-wrap" style="margin-top:14px"><table class="data">' +
      "<caption>Volumes in litres. The tank is not resized — this is the same build, a drier year." +
      "</caption>" +
      "<thead><tr><th>Month</th><th class='n'>Rain mm</th><th class='n'>Of normal</th>" +
      "<th class='n'>Harvest</th><th class='n'>Supplied</th><th class='n'>Shortfall</th>" +
      "</tr></thead><tbody>" + rows + "</tbody>" +
      "<tfoot><tr><td>Year</td><td class='n'>" + num(dy.annual_rainfall_mm, 1) +
      "</td><td class='n'>" + pct(dy.annual_fraction_of_normal) + "</td><td class='n'>" +
      num(dy.annual_roof_harvest_litres) + "</td><td class='n'>" +
      num(dy.annual_supplied_litres) + "</td><td class='n'>" +
      num(dy.annual_deficit_litres) + "</td></tr></tfoot></table></div>" +
      '<p class="fineprint" style="margin-top:8px">' + esc(dy.scenario) +
      " Across the full record annual totals run " + num(p.p10, 0) + " mm at the 10th " +
      "percentile, " + num(p.p50, 0) + " mm at the median and " + num(p.p90, 0) +
      " mm at the 90th.</p></section>"
    );
  }


  /**
   * The distribution behind the average: how often the design falls short.
   * The headline is the 90%-confidence figure, because that is the number a
   * household can plan around.
   */
  function renderRisk(d) {
    const r = d.risk_assessment;
    if (!r || !d.water_balance.tank_capacity_litres) return "";
    const rel = r.reliability_pct;
    const t = r.tank;
    const c = r.cloudburst;
    const prob = r.probability;

    const bar = (label, fraction) =>
      "<tr><td>" + esc(label) + '</td><td class="n">' + pct(fraction) + "</td>" +
      '<td><div class="meter"><i style="width:' + Math.round(fraction * 100) + '%"></i></div></td></tr>';

    const tiles = [
      tile("Covered in 9 years of 10", num(rel.p10, 0) + " <small>%</small>", "the planning figure", "good"),
      tile("Typical year", num(rel.p50, 0) + " <small>%</small>", "median of " + num(r.simulated_years) + " simulated years"),
      tile("Worst simulated year", num(rel.worst, 0) + " <small>%</small>", "of non-potable demand"),
      tile("Days without tank water", num(t.unmet_days_per_year_mean, 0), "per year, on average · up to " + num(t.longest_dry_supply_spell_days_p90, 0) + " days running in a bad year"),
    ];

    return (
      '<section class="block">' +
      sectionTitle("05", "How often it falls short", "daily simulation, " + num(r.simulated_years) + " years") +
      '<div class="callout ok"><strong>' + esc(r.guarantee.statement) + "</strong></div>" +
      '<div class="tiles">' + tiles.join("") + "</div>" +
      '<div class="table-wrap" style="margin-top:16px"><table class="data">' +
      "<caption>Chance that rainwater covers at least this share of non-potable demand in a year</caption>" +
      "<tbody>" +
      bar("at least 50%", prob.reliability_at_least_50_pct) +
      bar("at least 70%", prob.reliability_at_least_70_pct) +
      bar("at least 90%", prob.reliability_at_least_90_pct) +
      "</tbody></table></div>" +
      '<p class="fineprint" style="margin-top:10px">The monthly balance above says ' +
      num(r.monthly_model_reliability_pct, 0) + "%; stepping through the days gives " +
      num(rel.mean, 0) + "% on average, because a monthly step lets a small tank use rain that a daily " +
      "step would show overflowing (" + num(Math.abs(r.monthly_model_bias_pct_points), 1) +
      " points). The tank overflows on about " + num(t.overflow_days_per_year_mean, 0) +
      " days a year. A day of 64.5 mm or more (IMD heavy rain) occurs in " +
      pct(c.probability_of_heavy_rain_day_in_a_year) + " of years, and the wettest day of a typical year is about " +
      num(c.wettest_day_mm_p50, 0) + " mm." +
      (c.recharge_bypass_share_pct !== null
        ? " A recharge pit of this size would be bypassed by about " + num(c.recharge_bypass_share_pct, 1) + "% of the water sent to it."
        : "") +
      "</p><p class='fineprint'>" + esc(r.method) + "</p></section>"
    );
  }

  /* ---------------------------------------------- keep it working (live) */

  const TRACK_KEY = "rwh.system";

  function saveSystem(id) {
    try {
      if (id) window.localStorage.setItem(TRACK_KEY, id);
      else window.localStorage.removeItem(TRACK_KEY);
    } catch (err) {
      /* private mode: tracking still works for this page view */
    }
  }

  function renderTracker(d) {
    if (!d.water_balance.tank_capacity_litres) return "";
    return (
      '<section class="block no-print" id="tracker">' +
      sectionTitle("", "Keep it working", "after you build") +
      '<div class="track-intro"><p><strong>Once it is built, this keeps looking after it.</strong> ' +
      "Tell us how full the tank is now and then, and we will warn you before heavy rain, tell you " +
      "when the tank is running low, and check whether your roof delivers what the design expects.</p>" +
      '<p class="fineprint">Saves your design and tank readings on this computer. We store the pin only to about ' +
      "100 m, with no name or address.</p></div>" +
      '<div id="tracker-body"><button type="button" id="track-btn">Start tracking this system</button></div>' +
      "</section>"
    );
  }

  function trackerPanel(system, count) {
    const cap = system.spec.tank_capacity_litres;
    return (
      '<div class="gauge-wrap">' +
      '<div class="gauge" aria-hidden="true"><i id="gauge-fill" style="height:50%"></i>' +
      '<b id="gauge-label">50%</b></div>' +
      '<div class="gauge-controls">' +
      '<label for="tk-pct">How full is the tank today? <span class="unit">(tank holds ' + num(cap) + " L)</span></label>" +
      '<input type="range" id="tk-pct" min="0" max="100" step="5" value="50">' +
      '<div class="presets" role="group" aria-label="Quick levels">' +
      [["0", "Empty"], ["25", "¼"], ["50", "½"], ["75", "¾"], ["100", "Full"]]
        .map((p) => '<button type="button" class="chip" data-p="' + p[0] + '">' + p[1] + "</button>")
        .join("") +
      "</div>" +
      '<div class="field"><label for="tk-date">Reading date</label>' +
      '<input type="date" id="tk-date" value="' + new Date().toISOString().slice(0, 10) + '"></div>' +
      '<button type="button" id="tk-log">Save this reading</button>' +
      '<span class="fineprint" id="tk-count">' + count + " reading" + (count === 1 ? "" : "s") + " saved</span>" +
      "</div></div>" +
      '<div class="tk-cards">' +
      '<div class="tk-card"><h4>What should I do this week?</h4>' +
      "<p>Uses today's tank level and the rain forecast to flag overflow, low water and heavy rain.</p>" +
      '<button type="button" class="ghost" id="tk-advice">Show this week\'s advice</button></div>' +
      '<div class="tk-card"><h4>Is my roof performing as designed?</h4>' +
      "<p>Compares your readings with the rain that actually fell. Works best with three or more readings over rainy weeks.</p>" +
      '<button type="button" class="ghost" id="tk-fit">Check my roof</button></div>' +
      "</div>" +
      '<div id="tk-out" aria-live="polite"></div>' +
      '<p class="fineprint"><button type="button" class="linkish" id="tk-forget">Stop tracking and delete this system</button></p>'
    );
  }

  const PRIORITY = {
    high: ["Do now", "bad"],
    medium: ["Soon", "info"],
    info: ["For your information", "ok"],
  };

  function adviceHTML(a) {
    const actions = a.actions
      .map((x) => {
        const label = PRIORITY[x.priority] || PRIORITY.info;
        return (
          '<div class="callout ' + label[1] + '"><span class="badge">' + label[0] + "</span> " +
          esc(x.message) + "</div>"
        );
      })
      .join("");
    const bars = a.projection
      .map((p) => {
        const day = new Date(p.date + "T00:00:00").toLocaleDateString("en-IN", { weekday: "short" });
        return (
          '<div class="bar" title="' + esc(p.date) + ": tank " + num(p.tank_level_litres) + " L, rain " +
          num(p.forecast_rain_mm, 1) + " mm" + (p.overflow_litres ? ", overflow " + num(p.overflow_litres) + " L" : "") + '">' +
          '<span class="rain">' + (p.forecast_rain_mm >= 1 ? num(p.forecast_rain_mm, 0) + " mm" : "&nbsp;") + "</span>" +
          '<div class="col"><i style="height:' + Math.max(2, p.tank_level_pct) + "%\"></i></div>" +
          '<span class="pct">' + num(p.tank_level_pct) + "%</span><span class=\"day\">" + esc(day) + "</span></div>"
        );
      })
      .join("");
    return (
      actions +
      '<div class="spark" aria-label="Projected tank level by day">' + bars + "</div>" +
      '<p class="fineprint">Tank level taken from your ' + esc(a.tank_level_source) + ". About " +
      num(a.days_of_supply_without_rain, 1) + " days of supply if no rain falls. " + esc(a.note) + "</p>"
    );
  }

  function calibrationHTML(res) {
    const c = res.calibration;
    if (c.status !== "fitted") {
      return (
        '<div class="callout ok"><strong>Not enough readings yet.</strong> ' + esc(c.interpretation) +
        " Keep logging the tank level every week or two through the rains.</div>"
      );
    }
    const k = c.roof_efficiency_scale;
    const tone = c.credible_interval_90[0] <= 1 && c.credible_interval_90[1] >= 1 ? "ok" : k < 1 ? "bad" : "info";
    let out =
      '<div class="callout ' + tone + '"><strong>Your roof delivers about ' + num(k * 100, 0) +
      "% of what the design assumed</strong> (likely range " + num(c.credible_interval_90[0] * 100, 0) +
      "–" + num(c.credible_interval_90[1] * 100, 0) + "%). " + esc(c.interpretation) + "</div>";
    if (c.guarantee_after) {
      out +=
        '<p class="fineprint">What this means for you: the planning figure moves from ' +
        num(c.guarantee_before.reliability_pct, 0) + "% to " + num(c.guarantee_after.reliability_pct, 0) +
        "% of non-potable demand in 9 years out of 10. Based on " + c.intervals_used +
        " usable interval(s); typical error fell from " + num(c.rmse_litres_with_design_assumption) +
        " L to " + num(c.rmse_litres_after_fit) + " L.</p>";
    }
    return out;
  }

  async function wireTracker() {
    const body = $("tracker-body");
    if (!body) return;
    const say = (html) => { $("tk-out").innerHTML = html; };
    const fail = (err) => say('<div class="error">' + esc(err.message) + "</div>");
    const busy = (btn, text, work) => async () => {
      const label = btn.textContent;
      btn.disabled = true;
      btn.textContent = text;
      try { await work(); } catch (err) { fail(err); } finally { btn.disabled = false; btn.textContent = label; }
    };

    async function open(id) {
      const system = await getJSON("/api/systems/" + id);
      const existing = await getJSON("/api/systems/" + id + "/readings");
      body.innerHTML = trackerPanel(system, existing.count);

      const slider = $("tk-pct");
      const sync = () => {
        $("gauge-fill").style.height = slider.value + "%";
        $("gauge-label").textContent = slider.value + "%";
      };
      slider.addEventListener("input", sync);
      body.querySelectorAll(".chip").forEach((chip) =>
        chip.addEventListener("click", () => { slider.value = chip.dataset.p; sync(); })
      );

      $("tk-log").addEventListener("click", busy($("tk-log"), "Saving…", async () => {
        const res = await postJSON("/api/systems/" + id + "/readings", {
          date: $("tk-date").value, tank_level_pct: Number(slider.value),
        });
        $("tk-count").textContent = res.readings + " reading" + (res.readings === 1 ? "" : "s") + " saved";
        say('<div class="callout ok">Saved: tank about ' + slider.value + "% full on " + esc($("tk-date").value) + ".</div>");
      }));
      $("tk-advice").addEventListener("click", busy($("tk-advice"), "Checking the forecast…", async () => {
        say(adviceHTML(await getJSON("/api/systems/" + id + "/advisory")));
      }));
      $("tk-fit").addEventListener("click", busy($("tk-fit"), "Replaying the rain…", async () => {
        say(calibrationHTML(await postJSON("/api/systems/" + id + "/calibrate", {})));
      }));
      $("tk-forget").addEventListener("click", async () => {
        try {
          await getJSON("/api/systems/" + id, { method: "DELETE" });
          saveSystem(null);
          body.innerHTML = '<button type="button" id="track-btn">Start tracking this system</button>';
          wireTracker();
        } catch (err) { fail(err); }
      });
    }

    const start = $("track-btn");
    if (start) {
      start.addEventListener("click", async () => {
        start.disabled = true;
        start.textContent = "Setting up…";
        try {
          const created = await postJSON("/api/systems", state.lastPayload);
          saveSystem(created.system.id);
          await open(created.system.id);
        } catch (err) {
          start.disabled = false;
          start.textContent = "Start tracking this system";
          body.insertAdjacentHTML("beforeend", '<div class="error">' + esc(err.message) + "</div>");
        }
      });
    }
  }

  /* ------------------------------------------------------ bottom line, nav */

  /** The answer in three plain sentences, before any table. */
  function renderBottomLine(d) {
    const rec = d.recommendation;
    const bal = d.water_balance;
    const risk = d.risk_assessment;
    const cost = d.cost;
    const sav = d.savings;

    if (rec.label === "not_recommended") {
      return (
        '<section class="block bottomline warn"><span class="label">In short</span>' +
        "<h3>Rainwater harvesting is probably not worth building here</h3>" +
        "<p>" + esc((d.summary && d.summary[0]) || "The roof is too small for a worthwhile system.") + "</p></section>"
      );
    }

    const parts = [];
    if (bal.tank_capacity_litres && risk) {
      parts.push(
        "In a typical year rainwater can cover about <strong>" + num(risk.reliability_pct.mean, 0) +
        "%</strong> of the water you use for toilets, washing and the garden, and at least <strong>" +
        num(risk.guarantee.reliability_pct, 0) + "%</strong> in 9 years out of 10."
      );
    }
    if (bal.annual_recharge_litres > 0) {
      parts.push(
        "About <strong>" + kl(bal.annual_recharge_litres) + " kL</strong> a year goes back into the ground."
      );
    }
    if (cost.total_capital_cost_inr) {
      let line =
        "Expect to spend roughly <strong>" + rupees(cost.indicative_range_inr[0]) + " to " +
        rupees(cost.indicative_range_inr[1]) + "</strong>.";
      if (sav) {
        line += sav.pays_back_within_life
          ? " It pays for itself in about <strong>" + num(sav.payback_years, 0) + " years</strong>."
          : " It will not pay for itself in money terms; the benefit is water security and recharging the aquifer.";
      }
      parts.push(line);
    }

    return (
      '<section class="block bottomline"><span class="label">In short</span>' +
      "<h3>" + esc(rec.title) + "</h3>" +
      parts.map((x) => "<p>" + x + "</p>").join("") +
      '<p class="fineprint">This is a planning estimate. Open Full details to see how it was worked out.</p></section>'
    );
  }

  const NAV_LABELS = {
    "Why this structure": "Why",
    "What to build": "What to build",
    "Supply against demand": "Supply",
    "If the monsoon is weak": "Dry year",
    "How often it falls short": "Reliability",
    "Cost and saving": "Cost",
    "Byelaw check": "Byelaw",
    "Upkeep and limits": "Upkeep",
  };

  let navObserver = null;

  function buildJumpNav() {
    const nav = $("jump");
    if (!nav) return;
    if (navObserver) navObserver.disconnect();
    const sections = [...document.querySelectorAll("#report section.block")].filter(
      (sec) => !sec.closest(".fold") && sec.querySelector(".section-title h3") && NAV_LABELS[sec.querySelector(".section-title h3").textContent]
    );
    let number = 0;
    document
      .querySelectorAll('#report [data-panel="details"] .section-title .idx')
      .forEach((el) => {
        if (el.textContent.trim()) el.textContent = String(++number).padStart(2, "0");
      });
    nav.innerHTML = sections
      .map((sec, i) => {
        sec.id = "sec-" + i;
        return '<a href="#sec-' + i + '" data-t="sec-' + i + '">' + NAV_LABELS[sec.querySelector(".section-title h3").textContent] + "</a>";
      })
      .join("");
    nav.querySelectorAll("a").forEach((a) =>
      a.addEventListener("click", (e) => {
        e.preventDefault();
        const target = $(a.dataset.t);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      })
    );
    if (!("IntersectionObserver" in window)) return;
    navObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((en) => {
          if (en.isIntersecting) {
            nav.querySelectorAll("a").forEach((a) => a.classList.toggle("on", a.dataset.t === en.target.id));
          }
        });
      },
      { rootMargin: "-30% 0px -60% 0px" }
    );
    sections.forEach((sec) => navObserver.observe(sec));
  }

  function renderCost(d) {
    if (!d.cost.lines.length) return "";
    const c = d.cost;
    const s = d.savings;

    const lines = c.lines
      .map(
        (l) =>
          "<tr><td>" + esc(l.description) + "</td>" +
          '<td class="n">' + num(l.quantity, l.quantity < 100 ? 1 : 0) + " " + esc(l.unit) + "</td>" +
          '<td class="n">' + rupees(l.rate_inr) + "</td>" +
          '<td class="n">' + rupees(l.amount_inr) + "</td></tr>"
      )
      .join("");

    const savingsBlock = s
      ? specList("Water saved and what it is worth", s.rate_basis, [
          ["Water used from the tank", kl(s.annual_water_saved_litres) + " kL/yr"],
          ["Water returned to the aquifer", kl(s.annual_recharge_litres) + " kL/yr"],
          ["Value of water displaced", rupees(s.annual_gross_saving_inr) + "/yr"],
          ["Upkeep", "− " + rupees(c.annual_maintenance_inr) + "/yr"],
          ["Net saving", "<strong>" + rupees(s.annual_net_saving_inr) + "/yr</strong>"],
          ["Tanker loads avoided", num(s.tanker_loads_avoided_per_year, 1) + "/yr"],
          ["Payback", s.payback_years ? s.payback_years + " years" : "not within its life"],
          [
            "Over " + s.structure_life_years + " years",
            rupees(s.lifetime_net_benefit_inr),
          ],
        ])
      : "";

    const noteClass = !s
      ? "info"
      : s.pays_back_within_life
      ? "ok"
      : s.annual_net_saving_inr > 0
      ? ""
      : "bad";

    return (
      '<section class="block">' +
      sectionTitle("07", "Cost and saving", "indicative " + d.meta.price_base_year + " rates") +
      '<div class="two-col">' +
      '<div><div class="table-wrap"><table class="data">' +
      "<caption>Capital cost</caption>" +
      "<thead><tr><th>Item</th><th class='n'>Quantity</th><th class='n'>Rate</th><th class='n'>Amount</th></tr></thead>" +
      "<tbody>" + lines +
      '<tr class="sub"><td colspan="3">Plumbing and labour</td><td class="n">' +
      rupees(c.plumbing_and_labour_inr) + "</td></tr>" +
      '<tr class="sub"><td colspan="3">Contingency</td><td class="n">' +
      rupees(c.contingency_inr) + "</td></tr></tbody>" +
      '<tfoot><tr><td colspan="3">Total</td><td class="n">' +
      rupees(c.total_capital_cost_inr) + "</td></tr></tfoot>" +
      "</table></div>" +
      '<p class="fineprint" style="margin-top:8px">Likely range ' +
      rupees(c.indicative_range_inr[0]) + " to " + rupees(c.indicative_range_inr[1]) +
      ", depending on site access, material prices and contractor.</p></div>" +
      "<div>" + savingsBlock +
      (s ? '<div class="callout ' + noteClass + '">' + esc(s.note) + "</div>" : "") +
      "</div></div></section>"
    );
  }

  function renderByelaw(d) {
    const b = d.byelaw_check;
    const tone =
      b.applicable === null ? "info" : b.compliant === false ? "bad" : b.applicable ? "ok" : "info";
    const verdict =
      b.applicable === null
        ? "Applicability unknown"
        : !b.applicable
        ? "Voluntary on this plot"
        : b.compliant
        ? "The recommended system meets the minimum"
        : "The recommended system falls short of the minimum";

    return (
      '<section class="block">' +
      sectionTitle("08", "Byelaw check", b.reference) +
      '<div class="callout ' + tone + '"><strong>' + esc(verdict) + ".</strong> " +
      esc(b.reason) + "</div>" +
      '<div class="table-wrap" style="margin-top:14px"><table class="data">' +
      "<thead><tr><th>Provision</th><th class='n'>Required</th><th class='n'>Provided</th></tr></thead><tbody>" +
      "<tr><td>Storage per m² of roof</td><td class='n'>" + b.storage_minimum_litres_per_m2_roof +
      " L</td><td class='n'>" + num(b.storage_provided_litres_per_m2_roof, 1) + " L</td></tr>" +
      "<tr><td>Recharge per m² of roof</td><td class='n'>" + b.recharge_minimum_litres_per_m2_roof +
      " L</td><td class='n'>" + num(b.recharge_provided_litres_per_m2_roof, 1) + " L</td></tr>" +
      "</tbody></table></div>" +
      '<p class="fineprint" style="margin-top:8px">Either provision satisfies the rule. Confirm the ' +
      "figures against the current notification before using them in a plan sanction.</p></section>"
    );
  }

  function renderModel(d) {
    const ml = d.ml;
    const rows = [["Engine requested", esc(words(ml.mode))], ["Decision taken from", esc(ml.used === "ml" ? "trained classifier" : "rule engine")]];

    if (ml.prediction) {
      rows.push(
        ["Classifier", esc(ml.prediction.model)],
        ["Classifier label", esc(words(ml.prediction.label))],
        ["Classifier confidence", pct(ml.prediction.probability)],
        ["Agrees with the rules", ml.agrees_with_rules ? "yes" : "no"]
      );
    }
    if (state.model && state.model.metrics) {
      const m = state.model.metrics;
      if (m.test_accuracy) rows.push(["Holdout accuracy", pct(m.test_accuracy)]);
      if (m.test_f1_macro) rows.push(["Macro F1 (all labels equally)", pct(m.test_f1_macro)]);
      if (m.n_samples) rows.push(["Trained on", num(m.n_samples) + " labelled sites"]);
      if (typeof m.calibrated === "boolean") {
        rows.push([
          "Confidence calibrated",
          m.calibrated
            ? "yes, isotonic (error " + num(m.expected_calibration_error * 100, 1) + "%)"
            : "no — read the confidence as a ranking only",
        ]);
      }
    }

    const importances =
      state.model && state.model.feature_importances
        ? state.model.feature_importances.slice(0, 6)
        : [];

    const bars = importances.length
      ? '<div><div class="section-title" style="border:0;margin-bottom:6px"><h4 style="font-size:.92rem">What drives the choice</h4></div>' +
        '<table class="data"><tbody>' +
        importances
          .map(
            (f) =>
              "<tr><td>" + esc(f.label) + "</td><td style='width:45%'>" +
              '<span style="display:inline-block;height:8px;background:#176b7a;width:' +
              (f.importance * 100).toFixed(1) + '%"></span></td>' +
              '<td class="n">' + num(f.importance * 100, 1) + "%</td></tr>"
          )
          .join("") +
        "</tbody></table>" +
        '<p class="fineprint" style="margin-top:6px">Random-forest feature importances across the ' +
        "whole training set, not for this one site.</p></div>"
      : "";

    return (
      '<section class="block">' +
      sectionTitle("09", "Model and rules", "the two are cross-checked") +
      '<div class="two-col">' +
      specList("This request", ml.note || "", rows) +
      bars +
      "</div></section>"
    );
  }

  function renderNotes(d) {
    return (
      '<section class="block">' +
      sectionTitle("10", "Upkeep and limits", "read before building") +
      '<div class="two-col">' +
      '<div><h4 style="font-size:.95rem;margin-bottom:8px">Keeping it working</h4>' +
      '<ul class="note-list">' +
      d.maintenance.map((m) => "<li>" + esc(m) + "</li>").join("") +
      "</ul></div>" +
      '<div><h4 style="font-size:.95rem;margin-bottom:8px">What this does not tell you</h4>' +
      '<ul class="note-list">' +
      d.caveats.map((c) => "<li>" + esc(c) + "</li>").join("") +
      "</ul></div></div></section>"
    );
  }

  /**
   * One sentence on where this site's rainfall actually came from. Kept separate
   * from the soil and groundwater wording because the two differ in kind: the
   * rainfall is a measured gauge normal, the rest are estimates.
   */
  function rainfallProvenance(site) {
    const grade = site.rainfall_data_grade || "";
    if (grade === "ksndmc_hobli_normal") {
      return (
        "Rainfall is the KSNDMC rain-gauge normal for " + esc(site.hobli) +
        ", including its measured split across the three monsoon seasons; the shape within " +
        "each season follows the IMD Bengaluru City monthly normals."
      );
    }
    if (grade === "ksndmc_taluk_normal") {
      return (
        "Rainfall is the KSNDMC normal for " + esc(site.taluk) + " taluk - " + esc(site.hobli) +
        " has no gauge of its own - so it is measured but averaged over a wider area."
      );
    }
    return "Rainfall is a reference estimate, not a gauge reading.";
  }

  /* --------------------------------------------------- the short version */

  /** Everything a household needs to decide, without a table in sight. */
  function renderSummary(d) {
    const bal = d.water_balance;
    const sz = d.sizing;
    const sav = d.savings;
    const risk = d.risk_assessment;
    const dy = d.dry_year_outlook;
    const bye = d.byelaw_check;
    const rec = d.recommendation;

    if (rec.label === "not_recommended") {
      return (
        renderBottomLine(d) +
        '<p class="fineprint">If the roof is larger than you entered, or you also have open ground to ' +
        "recharge, change the details on the left and try again.</p>"
      );
    }

    const tiles = [];
    if (bal.tank_capacity_litres) {
      tiles.push(tile("Rainwater you'll use", kl(bal.annual_supplied_litres) + " <small>kL/yr</small>", "instead of mains or tanker water"));
    }
    if (bal.annual_recharge_litres > 0) {
      tiles.push(tile("Back into the ground", kl(bal.annual_recharge_litres) + " <small>kL/yr</small>", "recharging the aquifer"));
    }
    if (d.cost.total_capital_cost_inr) {
      tiles.push(tile("Cost to build", rupees(d.cost.total_capital_cost_inr), rupees(d.cost.indicative_range_inr[0]) + " to " + rupees(d.cost.indicative_range_inr[1])));
    }
    if (sav) {
      tiles.push(
        tile(
          sav.annual_net_saving_inr >= 0 ? "Saving each year" : "Yearly balance",
          rupees(sav.annual_net_saving_inr),
          sav.pays_back_within_life
            ? "pays back in " + num(sav.payback_years, 0) + " years"
            : sav.annual_net_saving_inr >= 0
            ? "after upkeep"
            : "upkeep costs more than the water saved",
          sav.annual_net_saving_inr > 0 ? "good" : "warn"
        )
      );
    }

    const build = [];
    if (sz.storage) {
      const st = sz.storage;
      build.push(
        "<li><strong>A " + num(st.recommended_litres) + " litre tank</strong>" +
          (st.additional_litres ? "" : " (your existing sump is enough)") +
          '<span>Stores roof water for toilets, washing and the garden through dry spells.</span></li>'
      );
    }
    if (sz.recharge_pit) {
      const p = sz.recharge_pit;
      build.push(
        "<li><strong>" + p.pits + " recharge pit" + (p.pits > 1 ? "s" : "") + ", each " + p.diameter_m +
          " m wide and " + p.depth_m + " m deep</strong>" +
          "<span>Filled with stones and sand; takes the overflow and soaks it into the ground.</span></li>"
      );
    }
    if (sz.borewell_recharge) {
      const b = sz.borewell_recharge;
      build.push(
        "<li><strong>" + b.units + " borewell recharge unit" + (b.units > 1 ? "s" : "") + "</strong>" +
          "<span>Sends filtered roof water down your borewell to refill the aquifer.</span></li>"
      );
    }

    const notes = [];
    if (risk && bal.tank_capacity_litres) {
      notes.push(
        "<li><strong>How dependable is it?</strong> " + esc(risk.guarantee.statement) + "</li>"
      );
    }
    if (dy && bal.tank_capacity_litres) {
      notes.push(
        "<li><strong>In a weak monsoon</strong> (about " + num(dy.annual_fraction_of_normal * 100, 0) +
          "% of normal rain), the share of water it supplies falls by roughly " +
          num(dy.reliability_drop_pct_points, 0) + " percentage points.</li>"
      );
    }
    if (bye && bye.applicable !== null) {
      notes.push(
        "<li><strong>Byelaw:</strong> " +
          (!bye.applicable
            ? "harvesting is voluntary on a plot this size, but still worthwhile."
            : bye.compliant
            ? "required on your plot, and this design meets it."
            : "required on your plot, and this design falls short. See the full details.") +
          "</li>"
      );
    }
    if (d.maintenance && d.maintenance.length) {
      notes.push("<li><strong>Upkeep:</strong> " + esc(d.maintenance[0]) + "</li>");
    }

    return (
      renderBottomLine(d) +
      (tiles.length ? '<div class="tiles tiles-summary">' + tiles.join("") + "</div>" : "") +
      (build.length
        ? '<section class="block"><h3 class="plain-h">What to build</h3><ul class="build">' + build.join("") + "</ul></section>"
        : "") +
      (notes.length
        ? '<section class="block"><h3 class="plain-h">Good to know</h3><ul class="know">' + notes.join("") + "</ul></section>"
        : "") +
      '<div class="cta no-print">' +
      '<button type="button" class="ghost" data-goto="details">See how this was worked out</button>' +
      (bal.tank_capacity_litres
        ? '<button type="button" data-goto="track">Keep it working after you build</button>'
        : "") +
      "</div>"
    );
  }

  function showTab(name) {
    document.querySelectorAll("#report .tab").forEach((t) => {
      const on = t.dataset.tab === name;
      t.classList.toggle("on", on);
      t.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll("#report .panel").forEach((p) => {
      p.hidden = p.dataset.panel !== name;
    });
    const tabs = document.querySelector("#report .tabs");
    if (tabs) tabs.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderReport(d) {
    state.lastReport = d;
    const site = d.site;
    const hasTank = !!d.water_balance.tank_capacity_litres;
    const now = new Date().toLocaleDateString("en-IN", {
      day: "numeric",
      month: "long",
      year: "numeric",
    });

    const head =
      '<div class="report-head">' +
      "<div><span class='label'>Your assessment</span>" +
      "<h2>" + esc(site.hobli) + "</h2>" +
      '<span class="where">' + esc(site.taluk) + " taluk · " + esc(site.district) +
      (site.bbmp_zone ? " · BBMP " + esc(site.bbmp_zone) + " zone" : "") +
      " · " + esc(now) + "</span></div>" +
      '<div class="spacer no-print">' +
      '<button type="button" class="ghost mobile-only" id="edit-btn">Edit my inputs</button> ' +
      '<button type="button" class="ghost" id="print-btn">Print</button></div>' +
      "</div>";

    const tabs =
      '<div class="tabs no-print" role="tablist" aria-label="Report views">' +
      '<button type="button" class="tab on" role="tab" aria-selected="true" data-tab="summary">Summary</button>' +
      '<button type="button" class="tab" role="tab" aria-selected="false" data-tab="details">Full details</button>' +
      (hasTank
        ? '<button type="button" class="tab" role="tab" aria-selected="false" data-tab="track">Keep it working</button>'
        : "") +
      "</div>";

    const details =
      '<nav class="jump no-print" id="jump" aria-label="Sections"></nav>' +
      renderHeadline(d) +
      renderWhy(d) +
      renderSpecs(d) +
      renderBalance(d) +
      renderDryYear(d) +
      renderRisk(d) +
      renderCost(d) +
      renderByelaw(d) +
      '<details class="fold"><summary>Technical detail: how the structure was chosen</summary>' +
      renderModel(d) +
      "</details>" +
      renderNotes(d) +
      '<div class="sheet-foot">' +
      rainfallProvenance(site) +
      " Soil from NBSS&amp;LUP/SoilGrids and groundwater from CGWB/India-WRIS are hobli-level " +
      "reference estimates, not site measurements. Boundaries and basemap from OpenStreetMap. " +
      "Generated by the recommendation engine v" + esc(d.meta.app_version) + ".</div>";

    $("empty-state").hidden = true;
    $("report").innerHTML =
      head +
      tabs +
      '<div class="panel" data-panel="summary">' + renderSummary(d) + "</div>" +
      '<div class="panel" data-panel="details" hidden>' + details + "</div>" +
      (hasTank ? '<div class="panel" data-panel="track" hidden>' + renderTracker(d) + "</div>" : "");

    document.querySelectorAll("#report .tab").forEach((t) =>
      t.addEventListener("click", () => showTab(t.dataset.tab))
    );
    document.querySelectorAll("#report [data-goto]").forEach((b) =>
      b.addEventListener("click", () => showTab(b.dataset.goto))
    );
    buildJumpNav();
    wireTracker();
    const editBtn = $("edit-btn");
    if (editBtn) editBtn.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
    const printBtn = $("print-btn");
    if (printBtn) printBtn.addEventListener("click", () => window.print());

    $("sheet").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function showError(message) {
    $("empty-state").hidden = true;
    $("report").innerHTML =
      '<div class="error"><strong>Could not produce a recommendation.</strong><br>' +
      esc(message) + "</div>" + ($("report").dataset.keep || "");
  }

  /* --------------------------------------------------------------- events */

  /* ------------------------------------------------------ validation */

  function clearErrors() {
    document.querySelectorAll(".field-error").forEach((el) => { el.hidden = true; });
    document.querySelectorAll(".invalid").forEach((el) => el.classList.remove("invalid"));
  }

  function fieldError(id, message) {
    const el = $(id + "-error");
    if (el) { el.textContent = message; el.hidden = false; }
    $(id).classList.add("invalid");
  }

  function locationError(message) {
    $("loc-error").textContent = message;
    $("loc-error").hidden = false;
    $("pin-readout").classList.add("invalid");
  }

  /** Returns the first element that needs attention, or null if the form is fine. */
  function validate(payload) {
    clearErrors();
    let first = null;
    if (!payload.lat && !payload.hobli) {
      locationError("Click the map to drop a pin on your house, or pick your area below.");
      first = $("pin-readout");
    }
    if (!payload.roof_area_m2 || payload.roof_area_m2 <= 0) {
      fieldError("roof_area_m2", "Enter your roof area. A 30×40 ft house is about 1,200 sq ft.");
      first = first || $("roof_area_m2");
    }
    if (!payload.household_size || payload.household_size < 1) {
      fieldError("household_size", "Enter how many people live in the house.");
      first = first || $("household_size");
    }
    return first;
  }

  /* --------------------------------------------------------- remembering */

  const FORM_KEY = "rwh.form";
  const REMEMBERED = [
    "roof_area_m2", "roof_type", "open_area_m2", "open_area_type", "household_size",
    "house_type", "daily_use_lpcd", "water_source", "existing_storage_litres",
    "plot_area_m2", "slope_pct", "storage_design_days", "engine", "hobli",
  ];

  function rememberForm() {
    try {
      const data = { unit: state.unit, has_borewell: $("has_borewell").checked, new_building: $("new_building").checked };
      REMEMBERED.forEach((id) => { data[id] = $(id).value; });
      window.localStorage.setItem(FORM_KEY, JSON.stringify(data));
    } catch (err) { /* private mode */ }
  }

  function restoreForm() {
    try {
      const data = JSON.parse(window.localStorage.getItem(FORM_KEY) || "null");
      if (!data) return false;
      if (data.unit && data.unit !== state.unit) setUnit(data.unit);
      REMEMBERED.forEach((id) => {
        if (data[id] != null && $(id).querySelector !== undefined) $(id).value = data[id];
      });
      $("has_borewell").checked = !!data.has_borewell;
      $("new_building").checked = !!data.new_building;
      if ($("hobli").value) {
        $("pin-coords").textContent = "using hobli centroid";
        $("pin-hint").textContent = $("hobli").value;
        loadSite();
      }
      return true;
    } catch (err) {
      return false;
    }
  }

  function setDefaults() {
    showArea("roof_area_m2", 1200 / SQFT_PER_M2);
    showArea("open_area_m2", 400 / SQFT_PER_M2);
    showArea("plot_area_m2", 2400 / SQFT_PER_M2);
    $("household_size").value = 4;
    $("existing_storage_litres").value = 0;
    $("slope_pct").value = 2;
    $("daily_use_lpcd").value = "";
    $("storage_design_days").value = "";
    $("has_borewell").checked = false;
    $("new_building").checked = false;
    if (state.params) {
      $("roof_type").value = state.params.defaults.roof_type;
      $("open_area_type").value = state.params.defaults.open_area_type;
    }
    updateConversion();
  }

  /* ------------------------------------------------------------- actions */

  function useExample() {
    setUnit("sqft");
    setDefaults();
    $("household_size").value = 4;
    $("water_source").value = "cauvery_and_borewell";
    $("has_borewell").checked = true;
    setPin(12.9352, 77.6245);
    if (state.map) state.map.setView([12.9352, 77.6245], 12);
    clearErrors();
    $("site-form").requestSubmit();
  }

  function useMyLocation() {
    if (!navigator.geolocation) {
      locationError("Your browser cannot share its location. Click the map instead.");
      return;
    }
    const btn = $("locate-btn");
    btn.disabled = true;
    btn.textContent = "Locating…";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btn.disabled = false;
        btn.textContent = "Use my location";
        const box = state.params && state.params.bounding_box;
        const { latitude: lat, longitude: lon } = pos.coords;
        if (box && (lat < box.min_lat || lat > box.max_lat || lon < box.min_lon || lon > box.max_lon)) {
          locationError("You appear to be outside the Bengaluru area this tool covers. Click the map to choose a spot.");
          return;
        }
        clearErrors();
        setPin(lat, lon);
        if (state.map) state.map.setView([lat, lon], 13);
      },
      () => {
        btn.disabled = false;
        btn.textContent = "Use my location";
        locationError("We could not get your location. Click the map instead.");
      },
      { timeout: 8000 }
    );
  }

  async function onSubmit(event) {
    event.preventDefault();
    const payload = buildPayload();
    const problem = validate(payload);
    if (problem) {
      problem.scrollIntoView({ behavior: "smooth", block: "center" });
      if (problem.focus && problem.tagName !== "DIV") problem.focus({ preventScroll: true });
      return;
    }

    rememberForm();
    const button = $("submit-btn");
    button.disabled = true;
    button.textContent = "Working it out…";
    $("empty-state").hidden = true;
    $("report").innerHTML =
      '<div class="loading" role="status"><span class="drop"></span>' +
      "<p><strong>Working out your recommendation…</strong><br>" +
      "Checking rainfall, soil and groundwater for your area, then simulating 2,000 years of Bengaluru rain.</p></div>";
    try {
      state.lastPayload = payload;
      renderReport(await postJSON("/api/recommend", payload));
    } catch (err) {
      showError(err.message);
    } finally {
      button.disabled = false;
      button.textContent = "Get my recommendation";
    }
  }

  function onReset() {
    $("site-form").reset();
    clearErrors();
    state.lat = null;
    state.lon = null;
    if (state.marker && state.map) {
      state.map.removeLayer(state.marker);
      state.marker = null;
    }
    $("pin-coords").textContent = "no pin set";
    $("pin-hint").textContent = "or choose a hobli";
    $("site-card").hidden = true;
    $("report").innerHTML = "";
    $("empty-state").hidden = false;
    setDefaults();
    try { window.localStorage.removeItem(FORM_KEY); } catch (err) { /* private mode */ }
  }

  /* ----------------------------------------------------------------- init */

  /** Keep the sticky rail's height in step with the real masthead height. */
  function syncHeaderHeight() {
    const masthead = document.querySelector(".masthead");
    if (!masthead) return;
    const height = Math.ceil(masthead.getBoundingClientRect().height);
    document.documentElement.style.setProperty("--head", height + "px");
  }

  async function init() {
    syncHeaderHeight();
    window.addEventListener("resize", syncHeaderHeight);
    $("site-form").addEventListener("submit", onSubmit);
    $("reset-btn").addEventListener("click", onReset);
    $("example-btn").addEventListener("click", useExample);
    $("example-btn-2").addEventListener("click", useExample);
    $("locate-btn").addEventListener("click", useMyLocation);
    document.querySelectorAll("#unit-switch button").forEach((b) =>
      b.addEventListener("click", () => { setUnit(b.dataset.unit); rememberForm(); })
    );
    $("site-form").addEventListener("input", (e) => {
      e.target.classList.remove("invalid");
      const err = $(e.target.id + "-error");
      if (err) err.hidden = true;
      if (e.target.id === "roof_area_m2") updateConversion();
      rememberForm();
    });
    $("hobli").addEventListener("change", () => {
      if ($("hobli").value) {
        state.lat = null;
        state.lon = null;
        clearErrors();
        $("pin-coords").textContent = "using hobli centroid";
        $("pin-hint").textContent = $("hobli").value;
        if (state.marker && state.map) {
          state.map.removeLayer(state.marker);
          state.marker = null;
        }
      }
      loadSite();
    });

    try {
      const [params, hoblis] = await Promise.all([
        getJSON("/api/parameters"),
        getJSON("/api/hoblis"),
      ]);
      state.params = params;
      state.hoblis = hoblis.hoblis;
      buildForm(params);
      buildHobliOptions(state.hoblis);
      $("meta-hoblis").textContent = hoblis.count;
      initMap(state.hoblis, params.bounding_box);
    } catch (err) {
      showError(
        "The service did not respond: " + err.message +
          ". Start it with: uvicorn app.main:app --reload"
      );
      return;
    }

    setDefaults();
    restoreForm();
    updateConversion();

    try {
      const model = await getJSON("/api/model");
      state.model = model;
      $("meta-model").textContent = model.available
        ? model.model + " · " + pct(model.metrics.test_accuracy || 0)
        : "rules only";
    } catch (err) {
      $("meta-model").textContent = "rules only";
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
