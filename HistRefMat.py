#
# Histograms comparing estimates of the energy lost by reflecting particles in the stopping target (ST):
#   - STTransit: the probabilistic ST material transit arcs (trkstarcs), made by LoopHelixFit/RegrowLoopHelix with STTransitSettings.
#     Each arc gives the expected energy loss (eloss) and its variance (elossvar) for the expected foil material path length.
#   - Intersections: the ST foil intersections of the extrapolated fit (trksegs with sid ST_Foils).  dmom is the scalar momentum change
#     in the positive time direction, converted here to an energy loss (-dmom*beta).  Near misses (inbounds false) are inactive and have dmom=0.
#   - MC: the MC truth energy loss (edep) of the SurfaceSteps of the matched SimParticle in the ST foils (trksegsmc with sid ST_Foils).
# Comparisons are made at 3 levels:
#   - per track (each fit of the reflection, upstream and downstream, separately): the sums over the whole extrapolated trajectory.
#     Every fit's extrapolation spans all the MC foil crossings, so the 3 totals are directly comparable.  Pulls use the STTransit
#     variance (the only estimate with a variance).
#   - per arc: STTransit arc vs the intersections inside its time range (plus ArcPad).  The MC is not compared per arc: the extrapolated
#     trajectory phase drifts from the true one by up to ~1 ns over several loops, so MC foil steps are often just outside the arcs.
#   - STTransit as a selector of particles that truly interact with at least one ST foil (MC ST energy loss > 0): the track sum
#     STTransit energy loss vs the MC energy loss (2D), and the efficiency and purity of cutting on the track sum STTransit energy loss.
#   - per foil crossing: active intersections matched to the MC foil step nearest in time within MaxFoilDt (less than half the ~5 ns loop
#     period, so the match identifies the same pass through the target).  The foil (sindex) is not required to match: accumulated
#     dip-angle error typically moves the extrapolated crossing to a neighboring foil.  Same-foil matches are also histogrammed separately.
#
import uproot
import awkward as ak
import behaviors
from matplotlib import pyplot as plt
import numpy as np
import math
import h5py
import SurfaceIds as SID
import HistUtil
import hist

class HistRefMat(object):
    def __init__(self,pdg):
        self.PDG = pdg
        PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}
        Masses = {11:0.51099895,13:105.6583755} # MeV
        self.PDGName = PDGNames[self.PDG]
        self.Mass = Masses[abs(self.PDG)]
        # cuts (same as HistReflections); tracks are selected on the MC truth |pdg|, so charge conjugates are included
        self.MinNHits = 15
        self.MinFitCon = 1.0e-6
        self.MinTQ = 0.2 # ANN output
        self.ArcPad = 0.3 # time pad for associating intersections with an arc (ns)
        self.MaxFoilDt = 2.0 # maximum time difference for matching an intersection to an MC foil step (ns)
        self.Fits = ["Up","Dn"] # trk index 0 = upstream fit, 1 = downstream fit
        self.LogEMin = -6.0 # lower edge of the log10(STTransit energy loss) histograms used for the efficiency and purity; smaller values (including 0) go in the first bin
        FitNames = {"Up":"Upstream fit","Dn":"Downstream fit"}
        # histogram definitions: name -> (bins, range, xlabel, title, labels)
        self.Labels = {"est":["STTransit","Intersections","MC"],
                       "diff":["STTransit-MC","Intersections-MC","STTransit-Intersections"],
                       "pull":["STTransit vs MC","STTransit vs Intersections"],
                       "num":["STTransit arcs","Intersections","MC foil steps"]}
        self.Defs = {}
        for fit in self.Fits:
            fn = self.PDGName+" "+FitNames[fit]
            self.Defs["TotELoss"+fit] = (100,[0.0,5.0],"Total ST Energy Loss (MeV)",fn+" ST Energy Loss",self.Labels["est"])
            self.Defs["TotDiff"+fit] = (120,[-3.0,3.0],"$\\Delta$ Total ST Energy Loss (MeV)",fn+" ST Energy Loss Difference",self.Labels["diff"])
            self.Defs["TotPull"+fit] = (100,[-20.0,20.0],"$\\Delta$ E/$\\sigma_{STTransit}$",fn+" ST Energy Loss Pull",self.Labels["pull"])
            self.Defs["TotN"+fit] = (21,[-0.5,20.5],"N",fn+" ST Arcs and Foil Crossings",self.Labels["num"])
            self.Defs["CutELoss"+fit] = (140,[self.LogEMin,1.0],"log$_{10}$(Total STTransit Energy Loss/MeV)",fn+" STTransit Energy Loss",["MC ST interaction","No MC ST interaction"])
        self.Defs["ArcELoss"] = (100,[0.0,1.0],"Arc ST Energy Loss (MeV)",self.PDGName+" ST Energy Loss per Arc",self.Labels["est"][0:2])
        self.Defs["ArcDiff"] = (100,[-1.0,1.0],"$\\Delta$ Arc ST Energy Loss (MeV)",self.PDGName+" ST Energy Loss Difference per Arc",self.Labels["diff"][2:3])
        self.Defs["ArcPull"] = (100,[-20.0,20.0],"$\\Delta$ E/$\\sigma_{STTransit}$",self.PDGName+" ST Energy Loss Pull per Arc",self.Labels["pull"][1:2])
        self.Defs["ArcSigma"] = (100,[0.0,0.5],"$\\sigma_{STTransit}$ (MeV)",self.PDGName+" STTransit Energy Loss Error per Arc",self.Labels["est"][0:1])
        self.Defs["ArcMatLen"] = (100,[0.0,1.0],"Expected Foil Path Length (mm)",self.PDGName+" STTransit Material per Arc",self.Labels["est"][0:1])
        self.Defs["FoilELoss"] = (100,[0.0,1.0],"Foil Energy Loss (MeV)",self.PDGName+" Energy Loss per Foil Crossing",["Intersection","MC"])
        self.Defs["FoilDiff"] = (100,[-1.0,1.0],"$\\Delta$ Foil Energy Loss (MeV)",self.PDGName+" Energy Loss Difference per Foil Crossing",["Intersection-MC","Intersection-MC same foil"])
        self.Defs["FoilDt"] = (100,[-2.0,2.0],"Intersection - MC time (ns)",self.PDGName+" Foil Crossing Time Difference",["Any foil","Same foil"])
        self.Defs["FoilDIndex"] = (21,[-10.5,10.5],"Intersection - MC foil index",self.PDGName+" Foil Crossing Index Difference",["Matched"])
        # 2D histograms: name -> (xbins, xrange, ybins, yrange, xlabel, ylabel, title)
        self.Defs2D = {}
        for fit in self.Fits:
            self.Defs2D["TotELossVsMC"+fit] = (100,[0.0,3.0],100,[0.0,3.0],"MC Total ST Energy Loss (MeV)","STTransit Total ST Energy Loss (MeV)",
                    self.PDGName+" "+FitNames[fit]+", MC ST Energy Loss > 0")
        self.H2 = {}
        for name,(nx,xr,ny,yr,xlabel,ylabel,title) in self.Defs2D.items():
            self.H2[name] = self.new_hist2d(name,nx,xr,ny,yr,xlabel,ylabel,title)
        self.H = {}
        for name,(bins,hrange,xlabel,title,labels) in self.Defs.items():
            for label in labels:
                self.H[(name,label)] = HistUtil.new_hist(name=name,label=label,bins=bins,range=hrange,xlabel=xlabel,title=title)
        # running sums for the summary
        self.Sums = {}
        self.Pulls = {} # pull values, for robust summary statistics

    def Print(self):
        print("HistRefMat, PDG",self.PDGName,"nhits >=",self.MinNHits,"fitcon >",self.MinFitCon,"trkqual >",self.MinTQ,
              "arc pad",self.ArcPad,"ns, foil match dt",self.MaxFoilDt,"ns")

    def new_hist2d(self,name,nx,xr,ny,yr,xlabel,ylabel,title):
        h = hist.Hist(hist.axis.Regular(nx,xr[0],xr[1],label=xlabel),hist.axis.Regular(ny,yr[0],yr[1],label=ylabel),name=name)
        h.title = title
        return h

    def fill(self,name,label,values):
        self.H[(name,label)].fill(np.asarray(ak.to_numpy(ak.flatten(values,axis=None)),dtype=float))

    def addSum(self,key,values):
        vals = np.asarray(ak.to_numpy(ak.flatten(values,axis=None)),dtype=float)
        n,s,s2 = self.Sums.get(key,(0,0.0,0.0))
        self.Sums[key] = (n+len(vals),s+vals.sum(),s2+(vals*vals).sum())
        if "Pull" in key[0]:
            self.Pulls.setdefault(key,[]).append(vals)

    def Loop(self,files,treename):
        NEvent = 0
        NTrk = {fit:0 for fit in self.Fits}
        Files = [f+":"+treename for f in files]
        ibatch = 0
        print("Processing batch ",end=' ')
        for batch,rep in uproot.iterate(Files,filter_name="/trk.nactive|trk.fitcon|trkqual.result|trksegs|trksegsmc|trkstarcs|trkmcsim/i",report=True):
            print(ibatch,end=' ')
            ibatch += 1
            NEvent += len(batch)
            nhits = batch['trk.nactive']
            fitcon = batch['trk.fitcon']
            tq = batch['trkqual.result']
            mcpdg = ak.fill_none(ak.firsts(batch['trkmcsim'].pdg,axis=2),0) # primary MC match of each track
            good = (nhits >= self.MinNHits) & (fitcon > self.MinFitCon) & (tq > self.MinTQ) & (abs(mcpdg) == abs(self.PDG))
            # STTransit arcs
            arcs = batch['trkstarcs']
            arctot = ak.sum(arcs.eloss,axis=2)
            arcvar = ak.sum(arcs.elossvar,axis=2)
            narc = ak.num(arcs,axis=2)
            # ST foil intersections, converted to energy loss
            segs = batch['trksegs']
            stsegs = segs[segs.sid == SID.ST_Foils()]
            mom = stsegs.mom.magnitude()
            stE = -stsegs.dmom*mom/np.sqrt(mom*mom + self.Mass*self.Mass)
            segtot = ak.sum(stE,axis=2)
            nseg = ak.count_nonzero(stsegs.inbounds,axis=2)
            # MC foil steps
            ssmc = batch['trksegsmc']
            stmc = ssmc[ssmc.sid == SID.ST_Foils()]
            mctot = ak.sum(stmc.edep,axis=2)
            nmc = ak.num(stmc,axis=2)
            hasmat = (narc > 0) | (nseg > 0) | (nmc > 0)
            # per-track totals, separately for each fit of the reflection
            for ifit,fit in enumerate(self.Fits):
                sel = good[:,ifit] & hasmat[:,ifit]
                NTrk[fit] += ak.count_nonzero(sel)
                atot = arctot[:,ifit][sel]
                avar = arcvar[:,ifit][sel]
                stot = segtot[:,ifit][sel]
                mtot = mctot[:,ifit][sel]
                for label,vals in zip(self.Labels["est"],[atot,stot,mtot]):
                    self.fill("TotELoss"+fit,label,vals)
                    self.addSum(("Tot",fit,label),vals)
                for label,vals in zip(self.Labels["diff"],[atot-mtot,stot-mtot,atot-stot]):
                    self.fill("TotDiff"+fit,label,vals)
                    self.addSum(("TotDiff",fit,label),vals)
                hasvar = avar > 0.0
                sig = np.sqrt(avar[hasvar])
                for label,vals in zip(self.Labels["pull"],[(atot-mtot)[hasvar]/sig,(atot-stot)[hasvar]/sig]):
                    self.fill("TotPull"+fit,label,vals)
                    self.addSum(("TotPull",fit,label),vals)
                for label,vals in zip(self.Labels["num"],[narc,nseg,nmc]):
                    self.fill("TotN"+fit,label,vals[:,ifit][sel])
                # STTransit as a selector of true ST interactions.  This uses all selected tracks, including those with no arcs or MC steps
                gsel = good[:,ifit]
                gatot = arctot[:,ifit][gsel]
                gmtot = mctot[:,ifit][gsel]
                mchit = gmtot > 0.0
                hb = self.H[("CutELoss"+fit,"MC ST interaction")].axes[0]
                logE = np.log10(np.maximum(ak.to_numpy(gatot),1e-30))
                logE = np.clip(logE,self.LogEMin+0.5*hb.widths[0],None) # zero and very small losses go in the first bin; large losses in the overflow
                mchit = ak.to_numpy(mchit)
                self.H[("CutELoss"+fit,"MC ST interaction")].fill(logE[mchit])
                self.H[("CutELoss"+fit,"No MC ST interaction")].fill(logE[~mchit])
                self.H2["TotELossVsMC"+fit].fill(ak.to_numpy(gmtot[mchit]),ak.to_numpy(gatot[mchit]))
            # per arc: STTransit vs the intersections within the arc time range
            selarcs = arcs[good]
            selsegs = stsegs[good]
            selE = stE[good]
            segte = ak.zip({"time":selsegs.time,"E":selE})
            pairs = ak.cartesian({"arc":selarcs,"seg":segte},axis=2,nested=True)
            inarc = (pairs.seg.time > pairs.arc.tentry - self.ArcPad) & (pairs.seg.time < pairs.arc.texit + self.ArcPad)
            arcsegE = ak.sum(ak.where(inarc,pairs.seg.E,0.0),axis=3)
            aE = selarcs.eloss
            asig = np.sqrt(selarcs.elossvar)
            self.fill("ArcELoss",self.Labels["est"][0],aE)
            self.fill("ArcELoss",self.Labels["est"][1],arcsegE)
            self.fill("ArcDiff",self.Labels["diff"][2],aE-arcsegE)
            self.addSum(("ArcDiff",self.Labels["diff"][2]),aE-arcsegE)
            self.addSum(("Arc",self.Labels["est"][0]),aE)
            self.addSum(("Arc",self.Labels["est"][1]),arcsegE)
            okvar = selarcs.elossvar > 0.0
            arcpull = (aE-arcsegE)[okvar]/asig[okvar]
            self.fill("ArcPull",self.Labels["pull"][1],arcpull)
            self.addSum(("ArcPull",self.Labels["pull"][1]),arcpull)
            self.fill("ArcSigma",self.Labels["est"][0],asig)
            self.fill("ArcMatLen",self.Labels["est"][0],selarcs.matlen)
            # per foil crossing: active intersections matched to the nearest-in-time MC foil step
            active = selsegs.inbounds
            fsegs = ak.zip({"time":selsegs.time[active],"sindex":selsegs.sindex[active],"E":selE[active]})
            fE = fsegs.E
            fmc = stmc[good]
            fpairs = ak.cartesian({"seg":fsegs,"mc":fmc},axis=2,nested=True)
            sdt = fpairs.seg.time - fpairs.mc.time
            best = ak.argmin(abs(sdt),axis=3,keepdims=True)
            bestdt = ak.firsts(sdt[best],axis=3)
            bestok = ak.fill_none(abs(bestdt) < self.MaxFoilDt,False)
            bestdi = ak.firsts((fpairs.seg.sindex - fpairs.mc.sindex)[best],axis=3)
            bestE = ak.firsts(fpairs.mc.edep[best],axis=3)
            matchedE = fE[bestok]
            matchedMC = bestE[bestok]
            matcheddt = bestdt[bestok]
            matcheddi = bestdi[bestok]
            same = matcheddi == 0
            self.fill("FoilELoss","Intersection",matchedE)
            self.fill("FoilELoss","MC",matchedMC)
            self.fill("FoilDiff","Intersection-MC",matchedE-matchedMC)
            self.fill("FoilDiff","Intersection-MC same foil",(matchedE-matchedMC)[same])
            self.fill("FoilDt","Any foil",matcheddt)
            self.fill("FoilDt","Same foil",matcheddt[same])
            self.fill("FoilDIndex","Matched",matcheddi)
            self.addSum(("FoilN","samefoil"),ak.num(matchedE[same],axis=2))
            self.addSum(("FoilN","mc"),ak.num(fmc,axis=2))
            self.addSum(("Foil","Intersection"),matchedE)
            self.addSum(("Foil","MC"),matchedMC)
            self.addSum(("FoilN","unmatched"),ak.num(fE,axis=2)-ak.num(matchedE,axis=2))
        print("\nFrom",NEvent,"events selected",NTrk["Up"],"upstream and",NTrk["Dn"],"downstream fits with ST material")
        self.Summary()

    def Summary(self):
        self.PrintEffPur()
        def ms(key):
            n,s,s2 = self.Sums.get(key,(0,0.0,0.0))
            if n == 0: return (0,0.0,0.0)
            mean = s/n
            return (n,mean,math.sqrt(max(0.0,s2/n-mean*mean)))
        def robust(key):
            vals = np.concatenate(self.Pulls.get(key,[np.zeros(0)]))
            if len(vals) == 0: return (0.0,0.0,0)
            q = np.percentile(vals,[15.87,50.0,84.13])
            return (q[1],0.5*(q[2]-q[0]),len(vals))
        for fit in self.Fits:
            print(fit,"fit totals (mean, rms in MeV):",", ".join("%s %.4f (%.4f)"%(l,*ms(("Tot",fit,l))[1:]) for l in self.Labels["est"]))
            print("   differences:",", ".join("%s %.4f (%.4f)"%(l,*ms(("TotDiff",fit,l))[1:]) for l in self.Labels["diff"]))
            print("   pulls (mean, rms; median, 68% half-width):",", ".join("%s %.3f, %.3f; %.3f, %.3f N=%d"%(l,*ms(("TotPull",fit,l))[1:],*robust(("TotPull",fit,l))) for l in self.Labels["pull"]))
        n,_,_ = ms(("Arc","STTransit"))
        print("Arcs: N",n,"mean STTransit %.4f, intersections %.4f, diff %.4f (rms %.4f), pull mean %.3f rms %.3f median %.3f (68%% half-width %.3f)"%(
            ms(("Arc","STTransit"))[1],ms(("Arc","Intersections"))[1],*ms(("ArcDiff","STTransit-Intersections"))[1:],*ms(("ArcPull","STTransit vs Intersections"))[1:],*robust(("ArcPull","STTransit vs Intersections"))[0:2]))
        nf,_,_ = ms(("Foil","Intersection"))
        nu = self.Sums.get(("FoilN","unmatched"),(0,0.0,0.0))[1]
        nsame = self.Sums.get(("FoilN","samefoil"),(0,0.0,0.0))[1]
        nmc = self.Sums.get(("FoilN","mc"),(0,0.0,0.0))[1]
        print("Foil crossings: MC steps",int(nmc),"intersections matched",nf,"(same foil",int(nsame),") unmatched",int(nu),
              "mean intersection %.4f, MC %.4f MeV"%(ms(("Foil","Intersection"))[1],ms(("Foil","MC"))[1]))

    def Write(self,savefile):
        with h5py.File(savefile,'w') as hdf5file:
            for h in self.H.values():
                HistUtil.save_hist(h,hdf5file)
            for name,h in self.H2.items():
                grp = hdf5file.create_group("/2D/"+name)
                grp.create_dataset("data",data=h.view())
                grp.create_dataset("xedges",data=h.axes[0].edges)
                grp.create_dataset("yedges",data=h.axes[1].edges)

    def Read(self,savefile):
        for (name,label) in self.H.keys():
            self.H[(name,label)] = HistUtil.load_hist(name=name,label=label,file=savefile)
        # overflow is not saved; the efficiency and purity assume the CutELoss upper edge is above all values
        with h5py.File(savefile,'r') as hdf5file:
            for name in self.H2.keys():
                self.H2[name].view()[:] = hdf5file["/2D/"+name+"/data"][:]

    # efficiency and purity for selecting true ST interactions by requiring the STTransit energy loss to be at least each bin lower edge
    def EffPur(self,fit):
        hhit = self.H[("CutELoss"+fit,"MC ST interaction")]
        hmiss = self.H[("CutELoss"+fit,"No MC ST interaction")]
        nhit = hhit.view(flow=True)[1:] # drop the (empty) underflow, keep the overflow
        nmiss = hmiss.view(flow=True)[1:]
        shit = np.cumsum(nhit[::-1])[::-1] # number passing a cut at each bin lower edge
        smiss = np.cumsum(nmiss[::-1])[::-1]
        cuts = np.power(10.0,hhit.axes[0].edges) # bin lower edges, plus the overflow edge
        eff = shit/max(shit[0],1)
        with np.errstate(invalid='ignore',divide='ignore'):
            pur = np.where(shit+smiss > 0,shit/(shit+smiss),np.nan)
        return cuts,eff,pur

    # plotting (modeled on the original PlotReflections)
    def plotSet(self,names,legloc="upper right"):
        fig, axs = plt.subplots(1,len(names),layout='constrained',figsize=(5*len(names),5))
        axs = np.atleast_1d(axs)
        for ax,name in zip(axs,names):
            for label in self.Defs[name][4]:
                HistUtil.plot(self.H[(name,label)],ax)
            ax.legend(loc=legloc)
        return fig

    def PlotTotals(self):
        for fit in self.Fits:
            self.plotSet(["TotELoss"+fit,"TotDiff"+fit,"TotPull"+fit])

    def PlotCounts(self):
        self.plotSet(["TotN"+fit for fit in self.Fits])

    def PlotArcs(self):
        self.plotSet(["ArcELoss","ArcDiff","ArcPull"])
        self.plotSet(["ArcSigma","ArcMatLen"])

    def PlotScatter(self):
        from matplotlib.colors import LogNorm
        fig, axs = plt.subplots(1,len(self.Fits),layout='constrained',figsize=(6*len(self.Fits),5))
        for ax,fit in zip(axs,self.Fits):
            h = self.H2["TotELossVsMC"+fit]
            data = h.view().T
            mesh = ax.pcolormesh(h.axes[0].edges,h.axes[1].edges,np.where(data>0,data,np.nan),norm=LogNorm(),cmap='viridis')
            lim = [h.axes[0].edges[0],h.axes[0].edges[-1]]
            ax.plot(lim,lim,'r--',linewidth=0.8,label="y = x")
            ax.set_xlabel(h.axes[0].label)
            ax.set_ylabel(h.axes[1].label)
            ax.set_title(h.title)
            ax.legend(loc="upper left")
            fig.colorbar(mesh,ax=ax)
        return fig

    def PlotEffPur(self):
        fig, axs = plt.subplots(1,2,layout='constrained',figsize=(12,5))
        for fit in self.Fits:
            cuts,eff,pur = self.EffPur(fit)
            cuts[0] = 0.0 # the first bin includes zero and losses below the lower edge
            for ax,vals,lab in zip(axs,[eff,pur],["Efficiency","Purity"]):
                ax.step(cuts[:-1],vals[:-1],where='post',label=lab+" "+fit)
        hb = self.H[("CutELoss"+self.Fits[0],"MC ST interaction")].axes[0]
        for ax,lab in zip(axs,["Efficiency","Purity"]):
            ax.set_xscale('log')
            ax.set_xlim(np.power(10.0,hb.edges[1]),np.power(10.0,hb.edges[-1]))
            ax.set_ylim(0.0,1.02)
            ax.set_xlabel("Minimum Total STTransit Energy Loss (MeV)")
            ax.set_ylabel(lab)
            ax.set_title(self.PDGName+" selecting true ST interactions: "+lab)
            ax.grid(True,which='both',alpha=0.3)
            ax.legend()
        # efficiency vs purity
        fig2, ax2 = plt.subplots(1,1,layout='constrained',figsize=(6,5))
        for fit in self.Fits:
            cuts,eff,pur = self.EffPur(fit)
            ax2.plot(eff[:-1],pur[:-1],label=fit+" fit")
        ax2.set_xlabel("Efficiency")
        ax2.set_ylabel("Purity")
        ax2.set_title(self.PDGName+" true ST interaction selection")
        ax2.grid(True,alpha=0.3)
        ax2.legend()
        return fig, fig2

    def PrintEffPur(self,cutvals=(1e-4,1e-3,0.01,0.03,0.05,0.1)):
        for fit in self.Fits:
            cuts,eff,pur = self.EffPur(fit)
            hhit = self.H[("CutELoss"+fit,"MC ST interaction")]
            hmiss = self.H[("CutELoss"+fit,"No MC ST interaction")]
            ntot = hhit.sum(flow=True)+hmiss.sum(flow=True)
            print(fit,"fit: fraction with a true ST interaction %.3f;"%(hhit.sum(flow=True)/max(ntot,1)),
                  " ".join("cut %.0e: eff %.3f pur %.3f"%(c,eff[np.searchsorted(cuts,c*(1-1e-9))],pur[np.searchsorted(cuts,c*(1-1e-9))]) for c in cutvals))

    def PlotFoils(self):
        self.plotSet(["FoilELoss","FoilDiff"])
        self.plotSet(["FoilDt","FoilDIndex"])
