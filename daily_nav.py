"""발행주식 수 및 지수 편입 저장소의 일별 NAV를 기준일 종가 1로 표시하고 KOSPI200 지수와 비교한다."""
from pathlib import Path
import ast
import os
import sys
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as md, font_manager

ROOT = Path(__file__).resolve().parent
OUT = ROOT / '보고서'
BASE = pd.Timestamp('2026-09-01')
COLORS = ['#922d3e','#197867','#52658d']
BENCH = 'KOSPI200 지수'
BENCH_COLOR = '#2b2f36'
LABELS = {'통합':'통합계좌','KOSPI200':'KOSPI200 편입','KOSPI100':'KOSPI100 편입'}
POST = '후속'          # 원장 이후 구간의 구간명 접두어
COST = .0025           # 편도 거래비용
LIQUIDITY = .10        # 당일·직전 20거래일 평균 거래대금의 각 10% 중 작은 한도


def checked(data):
    if not data.index.is_monotonic_increasing or not data.index.is_unique or BASE not in data.index:
        raise ValueError('기준일이 없거나 거래일이 중복 또는 역순입니다.')
    if not np.isfinite(data).all().all() or not data.gt(0).all().all():
        raise ValueError('일별 평가액을 확인하세요.')
    return data.loc[BASE:]


def kospi200(first, last):
    """네이버페이 증권의 KOSPI200 가격지수 일별 종가."""
    response = requests.get('https://api.finance.naver.com/siseJson.naver',
        params=dict(symbol='KPI200',requestType=1,timeframe='day',
                    startTime=(first-pd.Timedelta(days=14)).strftime('%Y%m%d'),endTime=last.strftime('%Y%m%d')),
        headers={'User-Agent':'Mozilla/5.0'},timeout=20)
    response.raise_for_status()
    rows = ast.literal_eval(response.text.strip())
    if rows[0][0] != '날짜' or rows[0][4] != '종가':
        raise ValueError('KOSPI200 시세 형식 변경')
    close = pd.Series({pd.Timestamp(r[0]):float(r[4]) for r in rows[1:]}).sort_index()
    if not close.gt(0).all():
        raise ValueError('KOSPI200 종가 확인 필요')
    return close


def draw(values, phase, returns):
    values = checked(values)
    rel = values.div(values.loc[BASE])
    index = kospi200(BASE, rel.index[-1])
    missing = rel.index.difference(index.index)
    if len(missing):
        raise ValueError(f'KOSPI200 종가 누락 {list(missing.date)}')
    bench_ret = index.pct_change().reindex(rel.index)
    bench = index.reindex(rel.index)/index.at[BASE]
    result = pd.concat([phase.rename('구간'),rel.add_suffix('_NAV'),returns.add_suffix('_일수익률'),
                        bench.rename(BENCH+'_NAV'),bench_ret.rename(BENCH+'_일수익률')],axis=1).loc[rel.index]
    post = phase.index[phase.str.startswith(POST)]
    if len(post):
        result.loc[post,'후속첫날종가1_통합NAV'] = values.loc[post,'통합']/values.at[post[0],'통합']
    OUT.mkdir(exist_ok=True)
    for family in ('Malgun Gothic','Noto Sans CJK KR','AppleGothic'):
        if any(f.name == family for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family']=family
            break
    plt.rcParams['axes.unicode_minus']=False
    plt.rcParams['svg.fonttype']='path'
    plt.rcParams['svg.hashsalt']='quantifi'
    fig,ax=plt.subplots(figsize=(10.5,5.0))
    fig.subplots_adjust(left=.10,right=.97,top=.74,bottom=.19)
    single = len(values.columns)==1
    title='발행주식 수 롱숏' if single else 'KOSPI200·100 편입 예측'
    main = values.columns[0]
    fig.text(.10,.92,title+'   |   일별 모의 NAV vs KOSPI200',fontsize=18,fontweight='bold',color='#202738')
    gap = rel[main].iloc[-1]-bench.iloc[-1]
    fig.text(.10,.855,f'2026.09.01 종가 = 1     /     최종 관측 {values.index[-1]:%Y.%m.%d}',fontsize=10,color='#49566b')
    fig.text(.10,.808,f'누적 수익률  {"전략" if single else LABELS.get(main,main)} {rel[main].iloc[-1]-1:+.2%}'
             f'   ·   KOSPI200 {bench.iloc[-1]-1:+.2%}   ·   차이 {gap*100:+.2f}%p',fontsize=10,color='#202738')
    ax.axhline(1,color='#737982',lw=.8,ls=':')
    ax.plot(bench.index,bench,color=BENCH_COLOR,lw=1.6,alpha=.75,label=BENCH)
    ax.scatter(bench.index[-1],bench.iloc[-1],s=14,color=BENCH_COLOR,zorder=3)
    for i,col in enumerate(values):
        line=rel[col]
        end=post[0] if len(post) else line.index[-1]+pd.Timedelta(days=1)
        back=line[line.index<end]
        ax.plot(back.index,back,color=COLORS[i],lw=2.4 if i==0 else 1.5,label='발행주식 수 전략' if single else LABELS.get(col,col))
        if len(post):
            live=line.loc[back.index[-1]:]
            ax.plot(live.index,live,color=COLORS[i],ls='--',lw=2 if i==0 else 1.4)
        ax.scatter(line.index[-1],line.iloc[-1],s=18,color=COLORS[i],zorder=3)
    if len(post):
        ax.axvspan(post[0],rel.index[-1],color='#d9e0e7',alpha=.45)
    ax.xaxis.set_major_locator(md.AutoDateLocator(minticks=4,maxticks=8))
    ax.xaxis.set_major_formatter(md.DateFormatter('%m.%d'))
    ax.grid(axis='y',color='#e0e2e6')
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(frameon=False,loc='best',ncol=len(values.columns)+1)
    ax.set_ylabel('NAV')
    note=('점선은 집행 원장 이후 보유분의 종가 평가 · 예정 청산일부터 거래대금 한도 안에서 매도 후 현금 보유'
          if len(post) else '각 거래일 종가 평가 · 첫날 일수익률은 CSV에 별도로 표시')
    fig.text(.10,.055,note+' · KOSPI200 가격지수: 네이버페이 증권',fontsize=9,color='#536070')
    pic=OUT/'일별_NAV.svg'
    tmp=pic.with_suffix('.tmp')
    fig.savefig(tmp,format='svg',metadata={'Date':None})
    plt.close(fig)
    tmp.replace(pic)
    target=OUT/'일별_NAV.csv'
    tmp=target.with_suffix('.tmp')
    result.to_csv(tmp,index_label='날짜',encoding='utf-8-sig',float_format='%.10f')
    tmp.replace(target)
    print(result.tail(1).to_string())


def issuance():
    source=pd.read_csv(ROOT/'성과/추적_일별수익률_NAV.csv',index_col='date',parse_dates=True)
    vals=source[['nav']].rename(columns={'nav':'발행주식 수'})
    ret=source[['return']].set_axis(vals.columns,axis=1)
    if not np.allclose(vals.iloc[:,0].pct_change().iloc[1:],ret.iloc[1:,0],atol=1e-9):
        raise ValueError('일별 NAV와 일수익률 불일치')
    draw(vals,pd.Series('OOS 이후 모의 운용',index=vals.index),ret)


def evaluate():
    from market_close import market_dates
    folder=ROOT/'04_results/kospi_pair_optimized_trend_20261124'
    records=pd.read_parquet(folder/'OOS_daily.parquet')
    names={'COMBINED':'통합','KOSPI200':'KOSPI200','KOSPI100':'KOSPI100'}
    values = records.pivot(index='date',columns='index_id',values='equity')[list(names)].rename(columns=names)
    returns = records.pivot(index='date',columns='index_id',values='return_daily')[list(names)].rename(columns=names)
    boundary=values.index[-1]
    phase=pd.Series('기존 OOS',index=values.index)
    saved=OUT/'일별_NAV.csv'
    if '--daily' not in sys.argv and saved.exists():
        old=pd.read_csv(saved,index_col='날짜',parse_dates=True)
        if boundary in old.index and np.allclose(
            old.loc[boundary,[c+'_NAV' for c in values]].astype(float),
            values.loc[boundary]/values.loc[BASE],rtol=1e-8):
            for day,row in old.loc[old.index>boundary].iterrows():
                if not str(row['구간']).startswith(POST):
                    raise ValueError('기존 후속 구간의 출처를 확인하세요.')
                values.loc[day]=[row[c+'_NAV']*values.at[BASE,c] for c in values]
                returns.loc[day]=[row[c+'_일수익률'] for c in returns]
                phase.at[day]=row['구간']
    if '--daily' in sys.argv:
        cache=ROOT/'비공개자료/종가캐시'
        # 청산 한도에 직전 20거래일 평균 거래대금이 필요하므로 원장 마감보다 넉넉히 앞에서 읽는다.
        market=market_dates(boundary-pd.offsets.BDay(30),os.environ['KRX_KEY_FILE'],cache)
        if boundary not in market:
            raise ValueError('마지막 원장의 공식 기준 종가 미확인')
        held=pd.read_parquet(folder/'OOS_holdings.parquet')
        amounts=held.loc[held.date.eq(boundary)].pivot_table(index='code',columns='index_id',values='market_value',aggfunc='sum',fill_value=0)
        amounts.index=amounts.index.str.removeprefix('A')
        cash=records.loc[records.date.eq(boundary)].set_index('index_id').cash.reindex(amounts.columns).astype(float)
        lots=pd.read_parquet(folder/'OOS_lots.parquet')
        open_lots=lots.loc[lots.actual_exit.isna()]
        exits=pd.to_datetime(open_lots.planned_exit).groupby(open_lots.index_id).min()
        for col in amounts:
            if not np.isclose(amounts[col].sum()+cash[col],values.at[boundary,col],rtol=1e-9):
                raise ValueError('포지션과 현금이 기말 평가액과 일치하지 않습니다.')
        prev=market[boundary].TDD_CLSPRC.reindex(amounts.index)
        if prev.isna().any() or not prev.gt(0).all():
            raise ValueError('보유분 기초 종가 누락')
        sessions=sorted(market)
        sales=[]
        for d,m in market.items():
            if d<=boundary:
                continue
            if d.year>2026:
                print('다음 회차(2027년 6월 정기변경) 매수 시작 · 새 집행 원장이 필요합니다.')
                break
            current=m.reindex(amounts.index)
            ref=current.TDD_CLSPRC-current.CMPPREVDD_PRC
            live=amounts.sum(axis=1).gt(0)
            if not current.TDD_CLSPRC[live].gt(0).all() or not np.allclose(ref[live],prev[live]):
                raise ValueError(f'{d.date()} 보유분 가격 또는 기업행위 확인 필요')
            equity=amounts.mul((current.TDD_CLSPRC/prev).where(live,1),axis=0)
            selling=[c for c in equity if c in exits and d>=exits[c]]
            if selling:
                # 예정 청산일 종가부터 두 전략이 같은 종목의 거래대금 한도를 공유해 매도한다.
                past=[s for s in sessions if s<d][-20:]
                if len(past)<20:
                    raise ValueError('청산 한도용 20거래일 거래대금 부족')
                adv=pd.concat([market[s].ACC_TRDVAL.reindex(equity.index) for s in past],axis=1).mean(axis=1)
                limit=np.minimum(LIQUIDITY*adv,LIQUIDITY*current.ACC_TRDVAL)
                position=equity[selling].sum(axis=1)
                sold=np.minimum(position,limit).where(position.gt(0),0)
                share=equity[selling].div(position.where(position.gt(0)),axis=0).fillna(0)
                for c in selling:
                    notional=share[c]*sold
                    cash[c]+=notional.sum()*(1-COST)
                    equity[c]-=notional
                    for code,v in notional[notional.gt(0)].items():
                        sales.append(dict(date=d,index_id=c,code='A'+code,side='sell',notional=v,fee=v*COST,limit=limit[code]))
            daily=equity.sum()+cash
            daily['통합']=daily.sum()
            values.loc[d]=daily[values.columns]
            returns.loc[d]=values.iloc[-1]/values.iloc[-2]-1
            phase.at[d]='후속 청산·현금' if selling else '후속 보유분 평가'
            amounts,prev=equity,current.TDD_CLSPRC.where(equity.sum(axis=1).gt(0),prev)
        if sales:
            pd.DataFrame(sales).to_csv(OUT/'후속_청산주문.csv',index=False,encoding='utf-8-sig',float_format='%.2f')
            print('청산 후 잔여 보유액',amounts.sum().round(0).to_dict())
    draw(values,phase,returns)


if __name__ == '__main__':
    issuance() if (ROOT/'CSI_strategy.ipynb').is_file() else evaluate()
