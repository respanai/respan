//go:build ignore

// go run ./tests/watch_loopback.go BASE_URL INPUT_URL
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/url"
	"os"

	span03 "github.com/respanai/respan/go-sdks/respan/span03"
)

func loopback(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := u.Hostname()
	return host == "localhost" || net.ParseIP(host).IsLoopback()
}

func run() error {
	if len(os.Args) != 3 || !loopback(os.Args[1]) || !loopback(os.Args[2]) {
		return fmt.Errorf("expected loopback BASE_URL and INPUT_URL")
	}
	client, err := span03.NewClient("test", os.Args[1])
	if err != nil {
		return err
	}
	cfg := span03.NewStreamConfig(span03.Question{ID: "door", Text: "door open?", Kind: span03.KindYesNo()})
	output := json.NewEncoder(os.Stdout)
	count := 0
	err = client.Watch(context.Background(), os.Args[2], cfg, func(result *span03.FrameResult) error {
		count++
		return output.Encode(map[string]any{"seq": result.Seq, "t": result.T, "count": count})
	})
	if err != nil {
		return err
	}
	return output.Encode(map[string]int{"count": count})
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
