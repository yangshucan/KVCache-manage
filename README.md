# usage
113:
```
./start_prefill.sh
./start_router.sh
```
112:
```
./start_decode.sh
```
test router:
```
python test_router.py
```
test metric:
shuffle:
```
python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \
      --num-requests 100 --request-rate 8 --max-concurrency 64 --context-limit 35000
```
w/o shuffle:
```
python test.py --dataset-path dataset/longdep_qa.jsonl --shared-prefix \
      --num-requests 100 --request-rate 8 --max-concurrency 64 --context-limit 35000 --disable-shuffle
```