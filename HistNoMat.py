#
# make histograms of reflecting particles that have no material (ST foil or IPA) intersections,
# split by particle charge (taken from the sign of the fit PDG code)
#
import uproot
import awkward as ak
import behaviors
import numpy as np
import SurfaceIds as SID
import h5py
import HistUtil

class HistNoMat(object):
    def __init__(self,momrange,pdg,sid):
        # particle type: the absolute PDG code (11=electron, 13=muon).  Both charges are histogrammed
        self.PDG = abs(pdg)
        PDGNames = {-13:"$\\mu^+$",-11:"$e^+$",11:"$e^-$",13:"$\\mu^-$"}
        # charge -> PDG code.  For leptons, a positive PDG code means negative charge
        self.Charges = [-1,1]
        self.ChargePDG = {-1:self.PDG, 1:-self.PDG}
        self.ChargeName = { q : PDGNames[self.ChargePDG[q]] for q in self.Charges }
        self.PDGName = PDGNames[self.PDG]
        # setup cuts
        self.MinNHits = 15
        self.MinFitCon = 1.0e-6
        self.MaxDeltaT = 5.0 # nsec
        self.MomRange = momrange
        self.MinTQ = 0.2 # ANN output
        # Surface Ids
        self.SID = sid
        self.CompName = SID.SurfaceName(sid)
        # binning
        nMomBins = 100
        momrange=(40.0,250.0)
        nhitrange=(0.5,200.5)
        nDeltaMomBins = 150
        deltaMomRange=(-10,5)
        nMomResBins = 150
        momResRange=(-3,3)
        nDeltaTimeBins = 100
        deltaTimeRange = [-8,8]
        nUpMatBins = 100
        upMatRange = [-8,1]
        # histograms are stored in a dictionary keyed by charge, then by histogram name.
        # The histogram label is the particle name, so the 2 charges are saved as /name/label
        self.H = {}
        for q in self.Charges:
            pn = self.ChargeName[q]
            h = {}
            # fit quality
            h["UpTQ"] = HistUtil.new_hist(name="NoMatUpTQ",bins=100,range=[0.0,1.0],label=pn,title="Up Track Quality, No Material",xlabel="ANN Result")
            h["DnTQ"] = HistUtil.new_hist(name="NoMatDnTQ",bins=100,range=[0.0,1.0],label=pn,title="Down Track Quality, No Material",xlabel="ANN Result")
            h["UpFitCon"] = HistUtil.new_hist(name="NoMatUpFitCon",bins=100,range=[0.0,1.0],label=pn,title="Up Fit Consistency, No Material",xlabel="Fit Consistency")
            h["DnFitCon"] = HistUtil.new_hist(name="NoMatDnFitCon",bins=100,range=[0.0,1.0],label=pn,title="Down Fit Consistency, No Material",xlabel="Fit Consistency")
            h["UpNHits"] = HistUtil.new_hist(name="NoMatUpNHits",bins=100,range=nhitrange,label=pn,title="Up Fit N Hits, No Material",xlabel="N Hits")
            h["DnNHits"] = HistUtil.new_hist(name="NoMatDnNHits",bins=100,range=nhitrange,label=pn,title="Down Fit N Hits, No Material",xlabel="N Hits")
            # momentum
            h["DnMom"] = HistUtil.new_hist(name="NoMatDnMom",label=pn,bins=nMomBins,range=momrange,xlabel="Fit Momentum (MeV)",title=pn+" Downstream Momentum at "+self.CompName+", No Material")
            h["UpMom"] = HistUtil.new_hist(name="NoMatUpMom",label=pn,bins=nMomBins,range=momrange,xlabel="Fit Momentum (MeV)",title=pn+" Upstream Momentum at "+self.CompName+", No Material")
            # momentum difference
            h["DnDeltaMom"] = HistUtil.new_hist(name="NoMatDnDeltaMom",label=pn,bins=nDeltaMomBins,range=deltaMomRange,xlabel="Downstream - Upstream Momentum (MeV)",title=pn+" Downstream $\\Delta$ Momentum at "+self.CompName+", No Material")
            h["UpDeltaMom"] = HistUtil.new_hist(name="NoMatUpDeltaMom",label=pn,bins=nDeltaMomBins,range=deltaMomRange,xlabel="Downstream - Upstream Momentum (MeV)",title=pn+" Upstream $\\Delta$ Momentum at "+self.CompName+", No Material")
            # upstream material effect
            h["UpMatFit"] = HistUtil.new_hist(name="NoMatUpMatFit",label=pn,bins=nUpMatBins,range=upMatRange,xlabel="$\\Delta$ Momentum (MeV)",title=pn+" Upstream Material $\\Delta$ P (NoMat) Fit")
            # resolution
            h["UpMomRes"] = HistUtil.new_hist(name="NoMatUpMomRes",label=pn,bins=nMomResBins,range=momResRange,xlabel="Reco-MC Momentum (MeV)",title=pn+" Upstream Track Momentum Resolution at "+self.CompName+", No Material")
            h["DnMomRes"] = HistUtil.new_hist(name="NoMatDnMomRes",label=pn,bins=nMomResBins,range=momResRange,xlabel="Reco-MC Momentum (MeV)",title=pn+" Downstream Track Momentum Resolution at "+self.CompName+", No Material")
            # time differences
            h["DnDeltaTime"] = HistUtil.new_hist(name="NoMatDnDeltaTime",label=pn,bins=nDeltaTimeBins,range=deltaTimeRange,xlabel="Downstream - Upstream time (ns)",title=pn+" Downstream-going $\\Delta$ Time at "+self.CompName+", No Material")
            h["UpDeltaTime"] = HistUtil.new_hist(name="NoMatUpDeltaTime",label=pn,bins=nDeltaTimeBins,range=deltaTimeRange,xlabel="Downstream - Upstream time (ns)",title=pn+" Upstream-going $\\Delta$ Time at "+self.CompName+", No Material")
            self.H[q] = h

    def Print(self):
        print("HistNoMat, nhits =",self.MinNHits,"Mom Range",self.MomRange,"Comparison at",self.CompName,"Particles",[self.ChargeName[q] for q in self.Charges])

    @staticmethod
    def fill(h,vals):
        # flatten any jagged structure before filling
        h.fill(ak.to_numpy(ak.flatten(vals,axis=None)))

    def Loop(self,files,treename):
        # global counts
        NEvent = 0
        NGood = 0
        NMatch = 0
        NNoMat = 0
        NFinal = {q:0 for q in self.Charges}
        # append tree to files for uproot
        Files = [f+":"+treename for f in files]
        ibatch = 0
        print("Processing batch ",end=' ')
        for batch,rep in uproot.iterate(Files,filter_name="/evtinfo|trk|trksegs|trksegsmc|trkqual/i",report=True):
            print(ibatch,end=' ')
            ibatch = ibatch+1
            segs = batch['trksegs'] # track fit samples
            nhits = batch['trk.nactive']  # track N hits
            fitcon = batch['trk.fitcon']  # track fit consistency
            fitpdg = batch['trk.pdg']  # track fit particle PDG code
            trkQual = batch['trkqual.result']  # track fit quality
            # Separate by upstream, downstream track
            upSegs = segs[:,0]
            dnSegs = segs[:,1]
            upFitCon = fitcon[:,0]
            dnFitCon = fitcon[:,1]
            upNhits = nhits[:,0]
            dnNhits = nhits[:,1]
            upTQ = trkQual[:,0]
            dnTQ = trkQual[:,1]
            upPDG = fitpdg[:,0]
            dnPDG = fitpdg[:,1]
            # MC
            trksegsmc = batch['trksegsmc']
            upSegsMC = trksegsmc[:,0]
            dnSegsMC = trksegsmc[:,1]
            assert((len(upSegs) == len(dnSegs)) & (len(upSegs) == len(upNhits)) & (len(upNhits) == len(dnNhits)) & (len(upTQ) == len(dnTQ)) & (len(upTQ) == len(upSegs)) & (len(upPDG) == len(upSegs)))
            NEvent += len(upSegs)

            # select based on fit quality
            upGoodFit = (upNhits >= self.MinNHits) & (upFitCon > self.MinFitCon) & (upTQ > self.MinTQ)
            dnGoodFit = (dnNhits >= self.MinNHits) & (dnFitCon > self.MinFitCon) & (dnTQ > self.MinTQ)
            NGood += ak.count_nonzero(upGoodFit & dnGoodFit)
            # select the segments of interest and require consistency
            updnseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() > 0.0) & upGoodFit
            dndnseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() > 0.0) & dnGoodFit
            upupseg = (upSegs.sid == self.SID) & (upSegs.mom.Z() < 0.0) & upGoodFit
            dnupseg = (dnSegs.sid == self.SID) & (dnSegs.mom.Z() < 0.0) & dnGoodFit
            updncnt = ak.sum(updnseg,axis=1)
            upupcnt = ak.sum(upupseg,axis=1)
            dnupcnt = ak.sum(dnupseg,axis=1)
            dndncnt = ak.sum(dndnseg,axis=1)
            goodMatch = (updncnt == dndncnt) & (updncnt == 1) & (upupcnt == dnupcnt) & (upupcnt == 1)
            NMatch += ak.count_nonzero(goodMatch)
            # no material requirement: no IPA or target foil intersections in either fit
            nfoil = ak.count_nonzero(upSegs.sid==SID.ST_Foils(),axis=1) + ak.count_nonzero(dnSegs.sid==SID.ST_Foils(),axis=1)
            nipa = ak.count_nonzero(upSegs.sid==SID.IPA(),axis=1) + ak.count_nonzero(dnSegs.sid==SID.IPA(),axis=1)
            nomat = (nipa==0) & (nfoil==0)
            NNoMat += ak.count_nonzero(goodMatch & nomat)
            # time difference
            dnDeltaTimeAll = dnSegs[dndnseg & goodMatch].time - upSegs[updnseg & goodMatch].time
            upDeltaTimeAll = dnSegs[dnupseg & goodMatch].time - upSegs[upupseg & goodMatch].time
            goodDeltaT = ak.all(abs(dnDeltaTimeAll) < self.MaxDeltaT,axis=1) & ak.all(abs(upDeltaTimeAll) < self.MaxDeltaT,axis=1)
            goodFinal = goodMatch & goodDeltaT & nomat

            # MC segment selection (charge-independent part)
            updnsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() > 0.0) & upGoodFit
            dndnsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() > 0.0) & dnGoodFit
            upupsegmc = (upSegsMC.sid == self.SID) & (upSegsMC.mom.Z() < 0.0) & upGoodFit
            dnupsegmc = (dnSegsMC.sid == self.SID) & (dnSegsMC.mom.Z() < 0.0) & dnGoodFit

            # split by charge: both fits must have the PDG code of this charge
            for q in self.Charges:
                h = self.H[q]
                qpdg = self.ChargePDG[q]
                isq = (upPDG == qpdg) & (dnPDG == qpdg)
                # time differences (before the time cut)
                tsel = goodMatch & nomat & isq
                self.fill(h["DnDeltaTime"],dnDeltaTimeAll[tsel])
                self.fill(h["UpDeltaTime"],upDeltaTimeAll[tsel])
                sel = goodFinal & isq
                NFinal[q] += ak.count_nonzero(sel)
                # fit quality
                self.fill(h["UpFitCon"],upFitCon[sel])
                self.fill(h["DnFitCon"],dnFitCon[sel])
                self.fill(h["UpNHits"],upNhits[sel])
                self.fill(h["DnNHits"],dnNhits[sel])
                self.fill(h["UpTQ"],upTQ[sel])
                self.fill(h["DnTQ"],dnTQ[sel])
                # momentum
                updnMom = upSegs[updnseg & sel].mom.magnitude()
                dndnMom = dnSegs[dndnseg & sel].mom.magnitude()
                upupMom = upSegs[upupseg & sel].mom.magnitude()
                dnupMom = dnSegs[dnupseg & sel].mom.magnitude()
                self.fill(h["UpMom"],updnMom)
                self.fill(h["DnMom"],dndnMom)
                self.fill(h["DnDeltaMom"],dndnMom - updnMom)
                self.fill(h["UpDeltaMom"],dnupMom - upupMom)
                # upstream material effect
                self.fill(h["UpMatFit"],dndnMom - upupMom)
                # MC truth
                updnMomMC = upSegsMC[updnsegmc & sel].mom.magnitude()
                dndnMomMC = dnSegsMC[dndnsegmc & sel].mom.magnitude()
                upupMomMC = upSegsMC[upupsegmc & sel].mom.magnitude()
                dnupMomMC = dnSegsMC[dnupsegmc & sel].mom.magnitude()
                updnGoodMC = ak.num(updnMomMC,axis=1)==1
                dndnGoodMC = ak.num(dndnMomMC,axis=1)==1
                upupGoodMC = ak.num(upupMomMC,axis=1)==1
                upGoodMC = updnGoodMC & upupGoodMC
                # resolution
                self.fill(h["UpMomRes"],upupMom[upupGoodMC] - upupMomMC[upupGoodMC])
                self.fill(h["DnMomRes"],dndnMom[dndnGoodMC] - dndnMomMC[dndnGoodMC])

        print("\nFrom", NEvent,"total events found", NGood, "with good reco,", NMatch,"matching reflections,", NNoMat, "with no material, and final selections",
              ", ".join(f"{NFinal[q]} {self.ChargeName[q]}" for q in self.Charges))

    def Write(self,savefile):
        with h5py.File(savefile, 'w') as hdf5file:
            for q in self.Charges:
                for h in self.H[q].values():
                    HistUtil.save_hist(h,hdf5file)
