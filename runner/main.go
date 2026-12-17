// Persistent, ordered worker pool for the versioned numerical protocol.
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

const maxFrame = 256 * 1024

type flagsList []string
func (a *flagsList) String() string { return strings.Join(*a, " ") }
func (a *flagsList) Set(s string) error { *a = append(*a, s); return nil }

type worker struct {
	cmd *exec.Cmd
	stdin io.WriteCloser
	writer *bufio.Writer
	scanner *bufio.Scanner
}
func scanner(r io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 4096), maxFrame)
	return s
}
func send(w *worker, line string) (string,error) {
	if len(line) > maxFrame { return "", errors.New("protocol frame too large") }
	if _, err := w.writer.WriteString(line+"\n"); err != nil { return "",err }
	if err := w.writer.Flush(); err != nil { return "",err }
	if !w.scanner.Scan() {
		if err:=w.scanner.Err(); err!=nil { return "",err }
		return "",errors.New("worker closed output")
	}
	return w.scanner.Text(),nil
}
func start(ctx context.Context, program string, args []string, cfg string) (*worker,error) {
	cmd:=exec.CommandContext(ctx,program,args...)
	cmd.Stderr=os.Stderr
	in,err:=cmd.StdinPipe(); if err!=nil{return nil,err}
	out,err:=cmd.StdoutPipe(); if err!=nil{in.Close();return nil,err}
	if err=cmd.Start();err!=nil{in.Close();return nil,err}
	w:=&worker{cmd:cmd,stdin:in,writer:bufio.NewWriter(in),scanner:scanner(out)}
	reply,err:=send(w,cfg)
	if err!=nil || reply!="OK1" {
		in.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		if err==nil{err=fmt.Errorf("invalid worker handshake %q",reply)}
		return nil,err
	}
	return w,nil
}
func sequence(line, prefix string) (uint64,error) {
	f:=strings.Fields(line)
	if len(f)<2||f[0]!=prefix{return 0,fmt.Errorf("invalid %s frame",prefix)}
	return strconv.ParseUint(f[1],10,64)
}
func chunk(workers []*worker, lines []string) ([]string,error) {
	result:=make([]string,len(lines))
	errs:=make([]error,len(workers))
	var wg sync.WaitGroup
	for i,w:=range workers {
		wg.Add(1)
		go func(i int,w *worker){
			defer wg.Done()
			for k:=i;k<len(lines);k+=len(workers) {
				expected,err:=sequence(lines[k],"P1");if err!=nil{errs[i]=err;return}
				reply,err:=send(w,lines[k]);if err!=nil{errs[i]=err;return}
				actual,err:=sequence(reply,"R1")
				if err!=nil||actual!=expected||len(strings.Fields(reply))!=17{
					errs[i]=fmt.Errorf("worker output does not match sequence %d",expected);return
				}
				result[k]=reply
			}
		}(i,w)
	}
	wg.Wait()
	for _,err:=range errs{if err!=nil{return nil,err}}
	return result,nil
}
func run(ctx context.Context, program string,args []string,n,batch int,input io.Reader,output io.Writer)(err error){
	s:=scanner(input)
	if !s.Scan(){return errors.New("missing model config")}
	cfg:=s.Text();if !strings.HasPrefix(cfg,"M1\t"){return errors.New("expected M1 config")}
	workers:=make([]*worker,0,n)
	defer func(){
		for _,w:=range workers{_ = w.stdin.Close()}
		for _,w:=range workers{
			if e:=w.cmd.Wait();err==nil && e!=nil{err=e}
		}
	}()
	for i:=0;i<n;i++{w,e:=start(ctx,program,args,cfg);if e!=nil{return e};workers=append(workers,w)}
	writer:=bufio.NewWriter(output)
	defer func(){if e:=writer.Flush();err==nil&&e!=nil{err=e}}()
	var expected uint64
	for {
		lines:=make([]string,0,batch)
		for len(lines)<batch && s.Scan(){
			l:=s.Text();if strings.TrimSpace(l)==""{continue}
			seq,e:=sequence(l,"P1");if e!=nil{return e}
			if seq!=expected{return fmt.Errorf("expected contiguous sequence %d, got %d",expected,seq)}
			expected++
			lines=append(lines,l)
		}
		if e:=s.Err();e!=nil{return e}
		if len(lines)==0{break}
		ordered,e:=chunk(workers,lines);if e!=nil{return e}
		for _,line:=range ordered{if _,e=writer.WriteString(line+"\n");e!=nil{return e}}
	}
	return nil
}
func main(){
	var args flagsList
	program:=flag.String("worker","","worker executable (Rust math-worker by default workflow)")
	flag.Var(&args,"worker-arg","repeat to pass an explicit worker argument")
	n:=flag.Int("workers",runtime.NumCPU(),"persistent workers")
	batch:=flag.Int("chunk",1024,"maximum buffered jobs per ordered chunk")
	timeout:=flag.Duration("timeout",10*time.Minute,"total run deadline")
	flag.Parse()
	if *program==""||*n<1||*n>128||*batch<1||*batch>100000||*timeout<=0{
		fmt.Fprintln(os.Stderr,"invalid runner configuration");os.Exit(2)
	}
	ctx,cancel:=context.WithTimeout(context.Background(),*timeout)
	defer cancel()
	if err:=run(ctx,*program,args,*n,*batch,os.Stdin,os.Stdout);err!=nil{
		fmt.Fprintln(os.Stderr,"runner:",err);os.Exit(1)
	}
}
