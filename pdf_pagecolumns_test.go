package askyourdocs

import (
	"strings"
	"testing"

	"github.com/ledongthuc/pdf"
)

func item(x, y float64, s string) pdf.Text {
	return pdf.Text{X: x, Y: y, W: 5 * float64(len(s)), FontSize: 10, S: s}
}

// twoColumnItems builds a page: a title across both columns, then n lines
// per column. The right column sits 4 points lower than the left.
func twoColumnItems(n int) []pdf.Text {
	items := []pdf.Text{item(72, 780, "A title that spans the whole width of the page here")}
	for i := 0; i < n; i++ {
		items = append(items, item(72, 740-float64(i)*12, "left line "+string(rune('a'+i))+" of the first column"))
	}
	for i := 0; i < n; i++ {
		items = append(items, item(320, 736-float64(i)*12, "right line "+string(rune('a'+i))+" of the second column"))
	}
	return items
}

func TestSplitPageColumns(t *testing.T) {
	groups := splitPageColumns(twoColumnItems(10))
	if len(groups) != 3 {
		t.Fatalf("want title, left, right; got %d groups", len(groups))
	}
	var got []string
	for _, g := range groups {
		for _, l := range groupLines(g) {
			got = append(got, l.Text)
		}
	}
	text := strings.Join(got, "\n")
	li, ri := strings.Index(text, "left line j"), strings.Index(text, "right line a")
	if !strings.HasPrefix(text, "A title") || li < 0 || ri < li {
		t.Fatalf("columns not read one after the other:\n%s", text)
	}
}

func TestSplitPageColumnsAligned(t *testing.T) {
	// Same baselines: a table or list pair, left to arrangeColumns.
	var items []pdf.Text
	for i := 0; i < 10; i++ {
		y := 740 - float64(i)*12
		items = append(items, item(72, y, "left line of the first column"), item(320, y, "right line of the second column"))
	}
	if g := splitPageColumns(items); g != nil {
		t.Fatalf("aligned columns split: %d groups", len(g))
	}
}

func TestSplitPageColumnsSingleColumn(t *testing.T) {
	var items []pdf.Text
	for i := 0; i < 30; i++ {
		items = append(items, item(72, 740-float64(i)*12, "a line of running text that fills the whole width of a single column page"))
	}
	if g := splitPageColumns(items); g != nil {
		t.Fatalf("single column split: %d groups", len(g))
	}
}
