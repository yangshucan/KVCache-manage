# Two-endpoint PD launch scripts

Target layout:

```text
113:
  prefill-0: 192.168.5.113:30000, GPU0, bootstrap 8998
  prefill-1: 192.168.5.113:30004, GPU1, bootstrap 8999

112:
  decode-0: 192.168.5.112:30001, GPU0
  decode-1: 192.168.5.112:30003, GPU1
  router:   0.0.0.0:8000
```

Start order:

```bash
# On 113
cd /home/kuangwei28/work/.sh_2inst
./start_prefill_all.sh

# On 112
cd /home/kuangwei28/work/.sh_2inst
./start_decode_all.sh

# On 112, after the four endpoints are ready
# POLICIES can be altered
cd /home/kuangwei28/work/.sh_2inst
PREFILL_POLICY=cache_aware DECODE_POLICY=cache_aware ./start_router_multi.sh
```

`start_prefill_all.sh` and `start_decode_all.sh` launch both instances first, then wait for their endpoints to become ready. The default ready timeout is 180 seconds.

Switch policies:

```bash
PREFILL_POLICY=round_robin DECODE_POLICY=round_robin ./start_router_multi.sh
PREFILL_POLICY=cache_aware DECODE_POLICY=cache_aware ./start_router_multi.sh
PREFILL_POLICY=cache_aware DECODE_POLICY=power_of_two ./start_router_multi.sh
```

If server warmup is unstable in a multi-instance run, use:

```bash
SKIP_SERVER_WARMUP=1 ./start_prefill_all.sh
SKIP_SERVER_WARMUP=1 ./start_decode_all.sh
```

Logs are written under:

```text
/home/kuangwei28/work/.sh_2inst/logs/
```

# Test
```bash
cd work
source venv/bin/activate
python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \
  --num-requests 150 --request-rate 8 --max-concurrency 32 --context-limit 35000
```

# Stop
```bash
cd /home/kuangwei28/work/.sh_2inst
./stop_all.sh
```
