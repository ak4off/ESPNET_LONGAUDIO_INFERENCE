#!/bin/bash

# model=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/valid.acc.ave_10best.till10epoch.pth
# config=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/config.yaml
# langu="<ta>"
# audio=/speech/akshaya/multiconvformer/audios/tam/sun_news.wav
# output_path=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/10ave_results
# logs_file=sun_news_logs


# python3 /speech/akshaya/Bilingual_longform/hindi/7oct_inf/inference.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}


model=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/18epoch.pth
config=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/config.yaml
langu="<ta>"
output_path=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/ProcessnoOVERLAP_18epoch_inf_results_EBFINFER

audio=/speech/akshaya/multiconvformer/audios/tam/sun_news.wav
logs_file=sun_news_logs
mkdir -p ${output_path}
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_sun_news.csv --output ${output_path}/clean_ta_sun_news.csv


audio=/speech/akshaya/multiconvformer/audios/tam/Iran_Israel.wav
logs_file=Iran_Israel_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_Iran_Israel.csv --output ${output_path}/clean_ta_Iran_Israel.csv


audio=/speech/akshaya/multiconvformer/audios/tam/Intermittent_Fasting.wav
logs_file=intermittent_fasting_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_Intermittent_Fasting.csv --output ${output_path}/clean_ta_Intermittent_Fasting.csv

JP_sir_audio=/speech/suma/k2/k2_expts/decodes/data/Tamil_news_videos

audio=${JP_sir_audio}/Debate_1.wav
logs_file=Debate1_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_Debate_1.csv --output ${output_path}/clean_ta_Debate_1.csv

audio=${JP_sir_audio}/Debate_2.wav
logs_file=Debate2_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_Debate_2.csv --output ${output_path}/clean_ta_Debate_2.csv

audio=${JP_sir_audio}/Debate_3.wav
logs_file=Debate3_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_Debate_3.csv --output ${output_path}/clean_ta_Debate_3.csv

audio=${JP_sir_audio}/News_1.wav
logs_file=News1_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_News_1.csv --output ${output_path}/clean_ta_News_1.csv

audio=${JP_sir_audio}/News_2.wav
logs_file=News2_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_News_2.csv --output ${output_path}/clean_ta_News_2.csv


audio=${JP_sir_audio}/News_3.wav
logs_file=News3_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

python3 /speech/akshaya/multiconvformer/postprocess.py --input ${output_path}/ta_News_3.csv --output ${output_path}/clean_ta_News_3.csv


audio=/speech/akshaya/multiconvformer/audios/tam/Lec001.wav
logs_file=Lec001_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}

audio=/speech/akshaya/multiconvformer/audios/tam/Lec002.wav
logs_file=Lec002_logs
python3 /speech/akshaya/multiconvformer/ebf_infer_overlap0.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}



# model=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/valid.acc.ave_10best.till10epoch.pth
# config=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/config.yaml
# langu="<ta>"
# audio=/speech/akshaya/multiconvformer/audios/tam/Iran_Israel.wav
# output_path=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/10ave_results
# logs_file=Iran_Israel_logs


# python3 /speech/akshaya/Bilingual_longform/hindi/7oct_inf/inference.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}


# model=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/18epoch.pth
# config=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/exp/config.yaml
# langu="<ta>"
# audio=/speech/akshaya/multiconvformer/audios/tam/Iran_Israel.wav
# output_path=/speech/akshaya/multiconvformer/ebranchformer/tamil/big_cdac/18epoch_inf_results
# logs_file=Iran_Israel_logs
# python3 /speech/akshaya/Bilingual_longform/hindi/7oct_inf/inference.py --model ${model} --config ${config} --audio ${audio} --lang "<ta>" --output_path ${output_path} > ${output_path}/${logs_file}
