// SHEP shape library: parametric building blocks for 3D printing. Units: mm.
// Every shape sits on the build plate (z = 0) and is centred on the origin in X/Y unless noted.
// Use with:  use <shep_shapes.scad>
// SHEP copies the modules you use into your final .scad, so it works on its own.

// Ring / donut: a round tube of radius r swept round a circle of radius R (to the tube's centre).
module torus(R = 20, r = 5, fn = 96) {
    translate([0, 0, r]) rotate_extrude($fn = fn) translate([max(R, r + 0.01), 0, 0]) circle(r = r, $fn = max(12, fn / 2));
}

// Hollow cylinder: pipe, washer, spacer, sleeve. od/id = outer/inner diameter.
module tube(od = 20, id = 16, h = 10, fn = 96) {
    difference() {
        cylinder(d = od, h = h, $fn = fn);
        translate([0, 0, -0.01]) cylinder(d = min(id, od - 0.2), h = h + 0.02, $fn = fn);
    }
}

// Box with rounded vertical edges. size = [x, y, z], r = corner radius.
module rounded_box(size = [40, 30, 20], r = 3, fn = 48) {
    rr = max(0.01, min(r, size[0] / 2 - 0.01, size[1] / 2 - 0.01));
    hull() for (x = [-1, 1], y = [-1, 1])
        translate([x * (size[0] / 2 - rr), y * (size[1] / 2 - rr), 0]) cylinder(r = rr, h = size[2], $fn = fn);
}

// Box with every edge and corner rounded (a soft block / pebble). r = edge radius.
module rounded_cube(size = [40, 30, 20], r = 3, fn = 32) {
    rr = max(0.01, min(r, size[0] / 2 - 0.01, size[1] / 2 - 0.01, size[2] / 2 - 0.01));
    hull() for (x = [-1, 1], y = [-1, 1], z = [0, 1])
        translate([x * (size[0] / 2 - rr), y * (size[1] / 2 - rr), rr + z * (size[2] - 2 * rr)]) sphere(r = rr, $fn = fn);
}

// Open-top box (enclosure, tray, case). inner = [x, y, z] usable space inside; base = floor thickness.
module enclosure(inner = [60, 40, 25], wall = 2, base = 2, r = 3, fn = 48) {
    difference() {
        rounded_box([inner[0] + 2 * wall, inner[1] + 2 * wall, inner[2] + base], r + wall, fn);
        translate([0, 0, base]) rounded_box([inner[0], inner[1], inner[2] + 1], r, fn);
    }
}

// Lid that pushes into enclosure() with the same inner/wall/r. lip = depth of the plug part.
module lid(inner = [60, 40], wall = 2, thickness = 2, lip = 3, clearance = 0.3, r = 3, fn = 48) {
    union() {
        rounded_box([inner[0] + 2 * wall, inner[1] + 2 * wall, thickness], r + wall, fn);
        translate([0, 0, thickness]) difference() {
            rounded_box([inner[0] - 2 * clearance, inner[1] - 2 * clearance, lip], max(0.5, r - clearance), fn);
            translate([0, 0, -0.01])
                rounded_box([inner[0] - 2 * clearance - 2 * wall, inner[1] - 2 * clearance - 2 * wall, lip + 0.02],
                            max(0.5, r - clearance - wall), fn);
        }
    }
}

// Six-sided prism (a nut shape without the hole). af = across flats.
module hex_prism(af = 10, h = 5) {
    cylinder(d = af / cos(30), h = h, $fn = 6);
}

// Hex nut. af = across flats (M3 ≈ 5.5), h = height, hole = bore diameter.
module hex_nut(af = 5.5, h = 2.4, hole = 3.2) {
    difference() {
        hex_prism(af, h);
        translate([0, 0, -0.01]) cylinder(d = hole, h = h + 0.02, $fn = 48);
    }
}

// CUTTER for a screw hole through a part of thickness h (use inside difference()).
// head_h > 0 adds a counterbore at the top; countersink = true adds a cone at the top instead.
module screw_hole(d = 3.2, h = 10, head_d = 6, head_h = 0, countersink = false, fn = 48) {
    union() {
        translate([0, 0, -0.01]) cylinder(d = d, h = h + 0.02, $fn = fn);
        if (countersink)
            translate([0, 0, h - (head_d - d) / 2]) cylinder(d1 = d, d2 = head_d, h = (head_d - d) / 2 + 0.01, $fn = fn);
        else if (head_h > 0)
            translate([0, 0, h - head_h]) cylinder(d = head_d, h = head_h + 0.01, $fn = fn);
    }
}

// Mounting post for a screw (PCB standoff). id = pilot hole for the screw.
module standoff(od = 6, id = 2.5, h = 8, fn = 48) {
    tube(od, id, h, fn);
}

// Cone or truncated cone (frustum). d2 = 0 for a point.
module cone(d1 = 20, d2 = 0, h = 20, fn = 96) {
    cylinder(d1 = d1, d2 = d2, h = h, $fn = fn);
}

// Square pyramid, base edge length `base`.
module pyramid(base = 30, h = 25) {
    rotate([0, 0, 45]) cylinder(d1 = base * sqrt(2), d2 = 0, h = h, $fn = 4);
}

// Half sphere sitting on its flat face. wall > 0 makes it a hollow shell.
module dome(d = 40, wall = 0, fn = 96) {
    intersection() {
        difference() {
            sphere(d = d, $fn = fn);
            if (wall > 0) sphere(d = d - 2 * wall, $fn = fn);
        }
        translate([-d, -d, 0]) cube([2 * d, 2 * d, d]);
    }
}

// Pill shape lying along X. length = end to end.
module capsule(d = 10, length = 40, fn = 48) {
    translate([0, 0, d / 2]) hull() for (x = [-1, 1])
        translate([x * max(0, length - d) / 2, 0, 0]) sphere(d = d, $fn = fn);
}

// L-shaped bracket: base along X, upright at x = 0. hole_d > 0 adds a hole in each leg.
// (Starts at the origin rather than centred.)
module l_bracket(length = 40, width = 20, height = 30, thickness = 4, hole_d = 0) {
    difference() {
        union() {
            cube([length, width, thickness]);
            cube([thickness, width, height]);
        }
        if (hole_d > 0) {
            translate([thickness + (length - thickness) / 2, width / 2, -0.01]) cylinder(d = hole_d, h = thickness + 0.02, $fn = 48);
            translate([-0.01, width / 2, thickness + (height - thickness) / 2]) rotate([0, 90, 0])
                cylinder(d = hole_d, h = thickness + 0.02, $fn = 48);
        }
    }
}

// Ramp / doorstop: full height at x = 0 sloping to nothing at x = size[0]. (Starts at the origin.)
module wedge(size = [30, 20, 10]) {
    rotate([90, 0, 0]) translate([0, 0, -size[1]])
        linear_extrude(height = size[1]) polygon([[0, 0], [size[0], 0], [0, size[2]]]);
}

// Coil spring / helix along Z. R = coil radius (to the wire centre), wire = wire diameter.
module spring(R = 10, wire = 2, pitch = 5, turns = 5, fn = 48) {
    linear_extrude(height = pitch * turns, twist = -360 * turns, slices = max(8, round(turns * fn)), $fn = max(12, fn / 2))
        translate([R, 0]) circle(d = wire);
}

// Flat star. points = number of points; r_out / r_in = tip / valley radius.
module star(points = 5, r_out = 20, r_in = 8, h = 5) {
    linear_extrude(height = h) polygon([for (i = [0 : 2 * points - 1])
        let(a = 90 + i * 180 / points, rr = (i % 2 == 0) ? r_out : r_in) [rr * cos(a), rr * sin(a)]]);
}

// Plate with raised text on top (name tag, label, sign).
module text_plate(txt = "SHEP", size = 10, depth = 1.5, plate = [60, 20, 3], r = 2) {
    union() {
        rounded_box(plate, r);
        translate([0, 0, plate[2]]) linear_extrude(height = depth)
            text(txt, size = size, halign = "center", valign = "center");
    }
}

// Body from outlines: side = [[x, z], ...] (length along X, height up Z), top = [[x, y], ...]
// (seen from above), optional front = [[y, z], ...] (seen from the front). Keeps only what's inside
// all of them. Great for vehicles, animals, furniture, tools: anything with a clear outline.
module silhouette(side = [[0, 0], [100, 0], [100, 30], [0, 30]], top = [[0, -20], [100, -20], [100, 20], [0, 20]], front = []) {
    big = 4 * max([for (p = concat(side, top, front)) max(abs(p[0]), abs(p[1]))]) + 10;
    if (len(front) > 2) {
        intersection() {
            rotate([90, 0, 0]) linear_extrude(height = big, center = true) polygon(side);
            translate([0, 0, -big / 2]) linear_extrude(height = big) polygon(top);
            rotate([90, 0, 90]) linear_extrude(height = big, center = true) polygon(front);
        }
    } else {
        intersection() {
            rotate([90, 0, 0]) linear_extrude(height = big, center = true) polygon(side);
            translate([0, 0, -big / 2]) linear_extrude(height = big) polygon(top);
        }
    }
}

// Smooth body through cross-sections along X: sections = [[x, [[y, z], ...]], ...], each outline
// seen from the front at that x. Hulls each neighbouring pair, so outlines should be convex.
module loft(sections = [[0, [[-10, 0], [10, 0], [10, 10], [-10, 10]]], [50, [[-15, 0], [15, 0], [15, 20], [-15, 20]]]]) {
    for (i = [0 : len(sections) - 2])
        hull() {
            translate([sections[i][0], 0, 0]) rotate([90, 0, 90]) linear_extrude(height = 0.01) polygon(sections[i][1]);
            translate([sections[i + 1][0], 0, 0]) rotate([90, 0, 90]) linear_extrude(height = 0.01) polygon(sections[i + 1][1]);
        }
}

// Four wheels for a vehicle running along X: axles at x = x0 and x0 + wheelbase, wheel centres
// track apart (side to side), wheel centres at height z (default: wheels touch z = 0).
module wheel_set(wheelbase = 100, track = 50, d = 30, w = 12, x0 = 0, z = -1, fn = 48) {
    zc = z < 0 ? d / 2 : z;
    for (x = [x0, x0 + wheelbase], y = [-track / 2, track / 2])
        translate([x, y, zc]) rotate([90, 0, 0]) cylinder(d = d, h = w, center = true, $fn = fn);
}
