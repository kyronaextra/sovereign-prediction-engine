package main

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

func TestWorkerHelper(t *testing.T) {
	if os.Getenv("SOVEREIGN_TEST_WORKER")!="1"{return}
	input:=scanner(os.Stdin)
	if !input.Scan(){os.Exit(2)}
	fmt.Println("OK1")
	for input.Scan(){
		seq,err:=sequence(input.Text(),"P1");if err!=nil{os.Exit(3)}
		fmt.Printf("R1\t%d\t0.5\t0.5\t0.5\t0.5\t1\t2147483648\tNA\t0.5\t0.5\tNA\tNA\tNA\t0\t1\t0\n",seq)
	}
	os.Exit(0)
}
func TestOrderedChunks(t *testing.T){
	t.Setenv("SOVEREIGN_TEST_WORKER","1")
	cfg:="M1\t1\n"
	for i:=0;i<35;i++{cfg+=fmt.Sprintf("P1\t%d\n",i)}
	ctx,cancel:=context.WithTimeout(context.Background(),10*time.Second);defer cancel()
	var out strings.Builder
	err:=run(ctx,os.Args[0],[]string{"-test.run=^TestWorkerHelper$"},4,7,strings.NewReader(cfg),&out)
	if err!=nil{t.Fatal(err)}
	rows:=strings.Split(strings.TrimSpace(out.String()),"\n")
	if len(rows)!=35{t.Fatalf("got %d rows",len(rows))}
	for i,row:=range rows{n,e:=sequence(row,"R1");if e!=nil||n!=uint64(i){t.Fatalf("out of order row %q",row)}}
}
func TestSequenceValidation(t *testing.T){
	if _,err:=sequence("R1\tbad","R1");err==nil{t.Fatal("bad seq accepted")}
	if _,err:=sequence("P1\t3","R1");err==nil{t.Fatal("bad prefix accepted")}
}
