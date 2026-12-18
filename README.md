# Pós-processamento CESM

Projeto simples para calcular climatologias e anomalias do CESM, gerar mapas de
precipitação e SST e produzir plumas do índice Niño 3.4.

## Dados

- Entrada: `/dados/mmclima/multimodelo/cesm`
- Hindcasts: 1993–2012
- Previsão: 2026
- Inicialização: agosto (`08`)
- Membros: `01` a `10`
- Meses nos arquivos: agosto a novembro (leads 0 a 3)
- Variáveis: `PRECT`, `SST` e `TREFHT`
- Saída: `/dados/mmclima/multimodelo/cesm/posproc`
- Produtos AROC e regiões: `posproc/verification/aroc` e `posproc/verification/regions`
- Figuras CAM7 de novembro de 2026: `posproc/figures/cam7/2026/init11`
- Mapas arquivados: `posproc/archive/renamed_maps`
- Entradas auxiliares e logs: `inputs` e `logs` na raiz dos dados CESM
- Histórico das etapas: [docs/](docs/)

## Ambiente

Ative o ambiente antes de executar os scripts:

```bash
subc
```

As dependências também estão listadas em `requirements.txt`.

## Fluxo planejado

1. `validate_inputs.py`: validação básica das entradas (implementada).
2. `process_climatology.py`: climatologias PRECT, SST e TREFHT de 1993–2012 (implementada).
3. `process_anomalies.py`: anomalias PRECT, SST e TREFHT da previsão de 2026 (implementada).
4. `process_nino34.py`: índice Niño 3.4.
5. `plot_anomaly_maps.py`: mapas de anomalia de precipitação (implementada).
6. `plot_sst_anomaly_maps.py`: mapas de anomalia de SST (implementada).
7. `plot_trefht_anomaly_maps.py`: mapas de anomalia de temperatura a 2 m (implementada).
8. `plot_nino34_plume.py`: plumas do Niño 3.4.
9. `run_all.py`: execução completa.

## Validação das entradas

```bash
subc
python validate_inputs.py --forecast-year 2026 --init-month 8
```

Os scripts de índices e gráficos serão implementados nas próximas etapas.

## Climatologia

```bash
subc
python process_climatology.py --start-year 1993 --end-year 2012 --init-month 8
```

A precipitação é salva em mm e a SST em °C. Os arquivos são gravados em
`/dados/mmclima/multimodelo/cesm/posproc/climatology`.

## Anomalias de 2026

```bash
subc
python process_anomalies.py --forecast-year 2026 --init-month 8
```

Os arquivos em `posproc/forecast` contêm forecast e anomalia por membro,
média do ensemble, anomalia da média e a climatologia de referência. PRECT é
expressa em mm; SST e TREFHT absolutas e suas anomalias são expressas em °C. Não é calculada dispersão
do ensemble nesta etapa. A TSM contém AUG, SEP, OCT, NOV e SON; PRECT e TREFHT
contêm SEP, OCT, NOV e SON.

## Pluma de anomalia do Niño 3.4

```bash
subc
python plot_nino34_plume.py --forecast-year 2026 --init-month 8
```

A figura combina as observações de março a julho com uma previsão por membro
de agosto a novembro. As previsões são médias espaciais simples de
`anomaly_member` em 5°S–5°N e 170°W–120°W. O PNG e a tabela CSV são gravados
em `posproc/figures/nino34`.

## Variante CAM7

Os arquivos CAM7 ficam em `/dados/mmclima/multimodelo/cesm/cam7`, com a
mesma organização `ANO/08`. O processamento usa somente os membros `01` a
`10`; o arquivo `ensmean.nc` é ignorado, pois a média do ensemble é calculada
pelo próprio código.

Para gerar climatologias, anomalias, mapas e a pluma CAM7 em uma única
execução:

```bash
subc
python run_all.py --variant cam7
```

Os produtos são gravados no mesmo `posproc`, sem substituir o CESM original,
usando o prefixo `cesm_cam7`. Os títulos das figuras identificam o modelo como
`CESM (CAM 7)`.

## Mapas de anomalia de precipitação

```bash
subc
python plot_anomaly_maps.py --forecast-year 2026 --init-month 8
```

São gerados oito PNGs em `posproc/figures/precipitation`: anomalia da média do
ensemble para SEP, OCT, NOV e SON, nas regiões global e América do Sul. O padrão
visual, a paleta e os domínios seguem os mapas do projeto `seasonal`.

## Mapas de anomalia de SST

```bash
subc
python plot_sst_anomaly_maps.py --forecast-year 2026 --init-month 8
```

São gerados oito PNGs em `posproc/figures/sst`: anomalia da média do ensemble
para SEP, OCT, NOV e SON, nas regiões global e América do Sul. Os mapas usam a
paleta de anomalia de T2M do projeto `seasonal` e preservam a máscara oceânica
já incorporada ao arquivo de SST.

## Mapas de anomalia de temperatura a 2 m

```bash
subc
python plot_trefht_anomaly_maps.py --forecast-year 2026 --init-month 8
```

São gerados oito PNGs em `posproc/figures/trefht`: SEP, OCT, NOV e SON nas
regiões global e América do Sul. Os níveis e as cores 47–61 reproduzem a paleta
de anomalia de T2M do projeto `seasonal`.

## Geração mensal de mapas e pluma CAM7

O gerador `generate_cam7_realtime.py` aceita qualquer mês de inicialização.
Usa quatro meses de entrada e gera mapas para o trimestre que começa no mês
seguinte. O mês padrão é novembro.

```bash
python generate_cam7_realtime.py --year 2026 --init-month 12
```

Para dezembro, a climatologia de 1993–2012 exclui 2010 por padrão, com 190
amostras. A opção repetível `--exclude-year` permite informar a lista de
exclusões. A pluma mostra as previsões dos quatro meses. Para incluir
observações OISST, use `--observed-csv` com as colunas `month,anomaly` para
os oito meses anteriores à inicialização.

## Verificação SON/DJF contra GPCP

`bash run_verification.sh` processa CESM e CESM CAM7 (1993–2012), com
interpolação por membro antes da média do ensemble e validação cruzada sem
calibração. Gera NetCDFs em `posproc` e mapas em `posproc/figures/verification`.
Veja [método, comandos e saídas](docs/10_verificacao_son_djf.md).
Após a execução, `python validate_verification_outputs.py` audita os produtos.

O BAM1.2 gerado na Egeon usa o mesmo fluxo: `bash run_bam_verification.sh`.
Veja [entradas, convenções e saídas BAM](docs/11_verificacao_bam_egeon.md).
