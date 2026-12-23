package main

import (
	"context"
	"errors"
	r "github.com/respanai/respan/go-sdks/respan"
	"os"
)

func check(ok bool, e error) {
	if e != nil {
		panic(e)
	}
	if !ok {
		panic("unexpected response")
	}
}
func main() {
	c, err := r.NewClient("", "")
	check(true, err)
	ctx := context.Background()
	for i, endpoint := range []r.Endpoint{c.Chat.Completions, c.Responses, c.Messages, {}} {
		body := r.JSON{"model": "test", "messages": []r.JSON{{"role": "user", "content": "hello"}}, "max_tokens": 8}
		if i == 1 {
			body = r.JSON{"model": "test", "input": "a"}
		}
		create, stream := endpoint.Create, endpoint.Stream
		if i == 3 {
			body = r.JSON{"model": "gemini", "contents": []r.JSON{{"role": "user", "parts": []r.JSON{{"text": "hello"}}}}}
			create, stream = c.Models.GenerateContent, c.Models.GenerateContentStream
		}
		result, e := create(ctx, body)
		check(result["ok"] == true, e)
		n := 0
		e = stream(ctx, body, func(row r.JSON) error {
			n++
			check(row["n"] == float64(n) && (n != 1 || row["text"] == "你好"), nil)
			return nil
		})
		check(n == 2, e)
	}
	_, err = c.Responses.Create(ctx, r.JSON{"model": "reject"})
	var status *r.HTTPError
	check(errors.As(err, &status) && status.Status == 429, nil)
	n := 0
	err = c.Watch(ctx, os.Getenv("VIDEO"), "Here?", func(*r.FrameResult) error { n++; return nil })
	check(n == 82, err)
}
