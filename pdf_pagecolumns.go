// Copyright 2026 Kai-Uwe Sattler
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

package askyourdocs

import (
	"math"
	"sort"
	"strings"

	"github.com/ledongthuc/pdf"
)

// Page-level column detection. arrangeColumns only helps where the lines of
// two columns share baselines. In a two-column article the columns often sit
// on different baselines (other leading, a figure in one column), so lines
// of both columns interleave by Y and the text reads left, right, left,
// right. splitPageColumns finds the gutter, a vertical strip that (almost)
// no line crosses, and returns the items in reading order: per band between
// full-width lines, the left column and then the right one.
const (
	gutterBin      = 2.0  // points per histogram bin
	minGutterWidth = 10.0 // points
	// maxGutterCrossing is the share of lines allowed to cross the gutter
	// (a title or caption spanning both columns).
	maxGutterCrossing = 0.1
	// minColumnLines is how many lines each column needs, so a table or a
	// form with a wide gap is not taken for columns.
	minColumnLines = 8
	// maxAlignedShare: when more of the left lines have a right line on the
	// same baseline, the columns are a table or a list pair, which
	// arrangeColumns handles.
	maxAlignedShare = 0.5
)

// splitPageColumns returns the items of a two-column page in reading order,
// one group per column and band, or nil when the page has no such layout.
func splitPageColumns(texts []pdf.Text) [][]pdf.Text {
	items := make([]pdf.Text, 0, len(texts))
	for _, t := range texts {
		if strings.TrimSpace(t.S) != "" {
			items = append(items, t)
		}
	}
	if len(items) < 2*minColumnLines {
		return nil
	}
	rows := rowIndex(items)
	if len(rows) < 2*minColumnLines {
		return nil
	}

	minX, maxX := math.Inf(1), math.Inf(-1)
	for _, t := range items {
		minX = math.Min(minX, t.X)
		maxX = math.Max(maxX, t.X+t.W)
	}
	n := int((maxX-minX)/gutterBin) + 1
	if n < 10 || maxX-minX < 4*minGutterWidth {
		return nil
	}
	// lines[b] = number of rows with an item over bin b.
	cover := make([]int, n)
	for _, row := range rows {
		seen := make([]bool, n)
		for _, t := range row {
			for b := int((t.X - minX) / gutterBin); b <= int((t.X+t.W-minX)/gutterBin) && b < n; b++ {
				seen[b] = true
			}
		}
		for b, ok := range seen {
			if ok {
				cover[b]++
			}
		}
	}

	// The widest quiet strip in the middle of the text.
	limit := int(maxGutterCrossing * float64(len(rows)))
	lo, hi := n*3/10, n*7/10
	bestStart, bestLen := -1, 0
	for b := lo; b < hi; {
		if cover[b] > limit {
			b++
			continue
		}
		e := b
		for e < n && cover[e] <= limit {
			e++
		}
		if e-b > bestLen {
			bestStart, bestLen = b, e-b
		}
		b = e
	}
	if bestStart < 0 || float64(bestLen)*gutterBin < minGutterWidth {
		return nil
	}
	gStart := minX + float64(bestStart)*gutterBin
	gEnd := minX + float64(bestStart+bestLen)*gutterBin

	// Sort every row's items into left, right, or across the gutter.
	type side int
	const (
		left side = iota
		right
		across
	)
	sideOf := func(t pdf.Text) side {
		switch {
		case t.X < gStart && t.X+t.W > gEnd:
			return across
		case t.X+t.W/2 < (gStart+gEnd)/2:
			return left
		}
		return right
	}
	var leftRows, rightRows []float64
	for _, row := range rows {
		var l, r, a bool
		for _, t := range row {
			switch sideOf(t) {
			case left:
				l = true
			case right:
				r = true
			default:
				a = true
			}
		}
		if a {
			continue
		}
		if l {
			leftRows = append(leftRows, row[0].Y)
		}
		if r {
			rightRows = append(rightRows, row[0].Y)
		}
	}
	if len(leftRows) < minColumnLines || len(rightRows) < minColumnLines {
		return nil
	}
	aligned := 0
	for _, y := range leftRows {
		for _, ry := range rightRows {
			if math.Abs(y-ry) <= lineTolerance {
				aligned++
				break
			}
		}
	}
	if float64(aligned) > maxAlignedShare*float64(len(leftRows)) {
		return nil
	}

	// Walk the rows from the top: rows crossing the gutter stand alone, the
	// rows between them form a band read left column first.
	var groups [][]pdf.Text
	var bandL, bandR []pdf.Text
	endBand := func() {
		if len(bandL) > 0 {
			groups = append(groups, bandL)
		}
		if len(bandR) > 0 {
			groups = append(groups, bandR)
		}
		bandL, bandR = nil, nil
	}
	for _, row := range rows {
		crosses := false
		for _, t := range row {
			if sideOf(t) == across {
				crosses = true
				break
			}
		}
		if crosses {
			endBand()
			groups = append(groups, row)
			continue
		}
		for _, t := range row {
			if sideOf(t) == left {
				bandL = append(bandL, t)
			} else {
				bandR = append(bandR, t)
			}
		}
	}
	endBand()
	return groups
}

// rowIndex groups items into rows by Y (within lineTolerance), from the top
// of the page down; each row keeps the drawing order of its items.
func rowIndex(items []pdf.Text) [][]pdf.Text {
	idx := make([]int, len(items))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return items[idx[a]].Y > items[idx[b]].Y })
	var rows [][]int
	var y float64
	for _, i := range idx {
		if len(rows) == 0 || math.Abs(y-items[i].Y) > lineTolerance {
			rows = append(rows, nil)
			y = items[i].Y
		}
		rows[len(rows)-1] = append(rows[len(rows)-1], i)
	}
	out := make([][]pdf.Text, len(rows))
	for r, ix := range rows {
		sort.Ints(ix)
		for _, i := range ix {
			out[r] = append(out[r], items[i])
		}
	}
	return out
}
