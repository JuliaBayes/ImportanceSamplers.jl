using BenchmarkTools, LinearAlgebra, Printf, Random, Statistics, TOML
using PureRNGs: Threefry4x32

comparison, output = ARGS
ispath(output) && error("Output already exists: $output")
include(joinpath(comparison,"signal_background_conditional.jl"))
const Conditional = SignalBackgroundConditional
const SC = Conditional.SC
const IS = SC.IS
BLAS.set_num_threads(1)

function run_arm(arm, model, seed, total)
    fit = SC.laplace(model)
    initial = IS.FactorStudentT(8.0,fit.location,1.2fit.factor)
    target = IS.LogTarget(SC.logtarget)
    if arm === :amis
        return IS.importance_sample(Threefry4x32(seed),target,model.data,
            IS.AMIS(initial; rounds=4, round_size=total÷4))
    end
    pilot = IS.importance_sample(Threefry4x32(seed+1_000_000),target,model.data,
        IS.AMIS(initial; rounds=4, round_size=total÷16))
    proposal = Conditional.fit_proposal(pilot)
    return IS.importance_sample(Threefry4x32(seed+2_000_000),target,model.data,
        IS.ImportanceSampling(proposal; nsamples=total-length(pilot)))
end

function measure(arm, model, seed, n)
    captured = Ref{Any}()
    bench = @benchmarkable $captured[] = run_arm($arm,$model,$seed,$n) samples=1 evals=1 gctrial=false
    t = median(run(bench; samples=1,warmup=false))
    return Dict("arm"=>string(arm),"seed"=>seed,"budget"=>n,"seconds"=>t.time/1e9,
        "bytes"=>t.memory,"allocations"=>t.allocs,"variance"=>var(captured[];corrected=false)[3])
end

model = SC.signal_background()
run_arm(:amis,model,1971,2^18)
run_arm(:conditional,model,1971,2^17)
budgets = [2^16,3*2^15,2^17]
screen = Dict[]
for seed in 1901:1906
    push!(screen,measure(:amis,model,seed,2^18))
    for budget in (isodd(seed) ? budgets : reverse(budgets))
        push!(screen,measure(:conditional,model,seed,budget))
    end
end
target = median(r["seconds"] for r in screen if r["arm"] == "amis")
cost(n) = median(r["seconds"] for r in screen if r["budget"] == n)
selected = argmin(n -> abs(log(cost(n)/target)),budgets)
println("Time screen: AMIS ",target," s. Conditional budgets ",budgets," take ",cost.(budgets)," s. Selected ",selected,".")

seeds = 2201:2300
rows = Dict[]
for seed in seeds
    for arm in (isodd(seed) ? (:amis,:conditional) : (:conditional,:amis))
        push!(rows,measure(arm,model,seed,arm === :amis ? 2^18 : selected))
    end
end

reference_file = joinpath(comparison,"signal-background-accuracy.toml")
ref = TOML.parsefile(reference_file)["models"][model.name]["reference"]
v, v_se = ref["variance"][3], ref["variance_mcse"][3]
by_arm = [filter(r -> r["arm"] == arm,rows) for arm in ("amis","conditional")]
errors = [[r["variance"] for r in rs] for rs in by_arm]
rng = Xoshiro(485_903)
resamples = [(rand(rng,eachindex(seeds),length(seeds)),v+v_se*randn(rng)) for _ in 1:2000]
rmse(x, ref) = sqrt(mean(abs2,x./ref .- 1))
for (rs,vs) in zip(by_arm,errors)
    time = [r["seconds"] for r in rs]
    avg = mean(vs)
    se = hypot(std(vs)/sqrt(length(seeds))/v,avg*v_se/v^2)
    bounds = quantile([rmse(vs[i],ref) for (i,ref) in resamples],[0.025,0.975])
    @printf("%s | %+.1f ± %.1f %% signed error | %.1f [%.1f, %.1f] %% RMSE | %.3f [%.3f, %.3f] s | %.1f MB\n",
        first(rs)["arm"],100(avg/v-1),100se,100rmse(vs,v),100bounds...,
        median(time),quantile(time,[0.25,0.75])...,median(r["bytes"] for r in rs)/1e6)
end
control,test = errors
paired = [rmse(test[i],ref)/rmse(control[i],ref) for (i,ref) in resamples]
println("Paired RMSE ratio: ",rmse(test,v)/rmse(control,v)," [",join(quantile(paired,[0.025,0.975]),", "),"]")
metadata = SC.metadata()
delete!(metadata,"package_path")
metadata["reference_sha256"] = bytes2hex(SC.sha256(read(reference_file)))
for file in ("signal_background_conditional.jl","signal_background_proposal.jl")
    metadata[file*"_sha256"] = bytes2hex(SC.sha256(read(joinpath(comparison,file))))
end
metadata["script_sha256"] = bytes2hex(SC.sha256(read(@__FILE__)))
open(io -> TOML.print(io,Dict("metadata"=>metadata,"seeds"=>collect(seeds),
    "selected"=>selected,"screen"=>screen,"runs"=>rows);sorted=true),output,"w")
