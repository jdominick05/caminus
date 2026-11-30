// The field count of Go struct types, for tools/entropy.py's `fields` check (ENTROPY.md, "The limits"). Standard library
// only; tools/entropy.py runs it with `go run` from tools/, outside the panel's module.
//
//	go run entropy_fields.go FILE:STRUCT...
//
// prints one count per argument, in order: the struct's named fields, an embedded field counting as one (`a, b int` is
// two). A file that does not parse, or a STRUCT that is not a top-level struct type of FILE, exits 1 and says which.
package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
)

func fields(f *ast.File, name string) (int, bool) {
	for _, d := range f.Decls {
		g, ok := d.(*ast.GenDecl)
		if !ok || g.Tok != token.TYPE {
			continue
		}
		for _, s := range g.Specs {
			ts := s.(*ast.TypeSpec)
			st, ok := ts.Type.(*ast.StructType)
			if !ok || ts.Name.Name != name {
				continue
			}
			n := 0
			for _, fl := range st.Fields.List {
				if len(fl.Names) == 0 {
					n++ // embedded
				} else {
					n += len(fl.Names)
				}
			}
			return n, true
		}
	}
	return 0, false
}

func main() {
	fset := token.NewFileSet()
	parsed := map[string]*ast.File{}
	for _, arg := range os.Args[1:] {
		i := strings.LastIndex(arg, ":")
		if i < 0 {
			fmt.Fprintf(os.Stderr, "entropy_fields: %q is not FILE:STRUCT\n", arg)
			os.Exit(1)
		}
		path, name := arg[:i], arg[i+1:]
		f, ok := parsed[path]
		if !ok {
			var err error
			if f, err = parser.ParseFile(fset, path, nil, parser.SkipObjectResolution); err != nil {
				fmt.Fprintf(os.Stderr, "entropy_fields: %v\n", err)
				os.Exit(1)
			}
			parsed[path] = f
		}
		n, found := fields(f, name)
		if !found {
			fmt.Fprintf(os.Stderr, "entropy_fields: %s has no struct type %s\n", path, name)
			os.Exit(1)
		}
		fmt.Println(n)
	}
}
