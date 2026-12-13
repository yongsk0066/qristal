package dev.qristal.android;

import java.nio.file.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.CRC32;

/**
 * Runs the actual Kotlin classes from an AAR and host JNI on identical Gray8 data.
 * TSV: id, file, byte offset, width, height, expected hex bytes ("-" for negative).
 * An empty result is recorded as a miss and is not a wire contract failure.
 * This does not exercise ART or Android camera hardware.
 */
public final class RecoverySmoke {
    private static void expect(boolean condition) {
        if (!condition) throw new AssertionError();
    }
    private static long crc(float[] floats) {
        CRC32 hash = new CRC32();
        for (float f : floats) {
            int value = Float.floatToRawIntBits(f);
            for (int j=0; j<32; j+=8) hash.update(value >>> j);
        }
        return hash.getValue();
    }

    private static float bilinear(byte[] data, int width, int height, Point2D p) {
        double x=Math.max(0, Math.min(width-1, p.getX()));
        double y=Math.max(0, Math.min(height-1, p.getY()));
        int i=(int)x, j=(int)y, next=Math.min(i+1,width-1);
        int top=j*width, low=Math.min(j+1,height-1)*width;
        double dx=x-i, dy=y-j;
        double a=(data[top+i]&255)*(1-dx)+(data[top+next]&255)*dx;
        double b=(data[low+i]&255)*(1-dx)+(data[low+next]&255)*dx;
        return (float)(a*(1-dy)+b*dy);
    }
    /** Reject a receipt whose projected taps do not independently reproduce
     * the reported optical statistic. Do not count unsupported sources. */

    /** Replay the measured local operator and both puncture masks without
     * using a decoded symbol as a reference to the observed signs. */
    private static void checkRail(String id, RailEvidence field, ApertureEvidence a, int n, float[] llr) {
        final int count=n*n;
        float[] ordered=a.getLuma().clone();
        Arrays.sort(ordered);
        boolean dark=a.getResponse().getModel().equals("dark-rail");
        float scale=dark?ordered[count*92/100]:255f-ordered[count-1-count*92/100];
        expect(scale==field.getScale());
        float[] curvature=new float[count];
        double maxEnergy=0;
        int[] observed=new int[2], missing=new int[2];
        for(int i=0;i<count;i++){
            float[] p=field.measured(i);
            float x=(p[0]+p[2]-2*p[1]+p[3]+p[5]-2*p[4]+p[6]+p[8]-2*p[7])/3;
            float y=(p[0]+p[6]-2*p[3]+p[1]+p[7]-2*p[4]+p[2]+p[8]-2*p[5])/3;
            curvature[i]=x*x+y*y;
        }
        ordered=curvature.clone();
        Arrays.sort(ordered);
        float sigma2=Math.max(1f,ordered[count/2]/(2f*(float)Math.log(2.)));
        expect(Math.abs(sigma2-field.getVariance())<1e-5);
        for(int i=0;i<count;i++){
            float[] p=field.measured(i);
            float inv=1/(6*.31f);
            float dx=((p[2]-p[0])+(p[5]-p[3])+(p[8]-p[6]))*inv;
            float dy=((p[6]-p[0])+(p[7]-p[1])+(p[8]-p[2]))*inv;
            float k=curvature[i]/(9*sigma2);
            float g2=(dx*dx+dy*dy)/(1+k*k);
            float d=dark?a.getLuma()[i]:255f-a.getLuma()[i];
            float energy=(float)Math.sqrt(d*d+4*g2);
            maxEnergy=Math.max(maxEnergy,Math.abs(energy-field.getEnergy()[i]));
            float confidence=d<=scale/255f?0f:d+(float)Math.sqrt(g2);
            float upper=.375f*scale;
            int r=i/n,c=i%n;
            for(int j=Math.max(0,r-2);j<=Math.min(n-1,r+2);j++)
                for(int l=Math.max(0,c-2);l<=Math.min(n-1,c+2);l++)
                    upper=Math.max(upper,field.getEnergy()[j*n+l]);
            expect(upper/3f==field.getThreshold()[i]);
            float v=Math.max(-confidence,Math.min(confidence,energy-upper/3f))/scale;
            float measured=Math.max(-12f,Math.min(12f,v*(dark?14f:-14f)));
            expect(measured==llr[i]); // +0 and -0 are both erasures
            expect((a.getCosts()[i]&255)==(int)Math.min(254f,1f+512f*Math.abs(v)));
        }
        expect(maxEnergy<1e-4);
        int[] first={0,1,2,3,4,5,7,8,7,5,4,3,2,1,0};
        for(int j=0;j<15;j++){
            int[] at={j<8?8*n+first[j]:first[j]*n+8,
                j<7?(n-1-j)*n+8:8*n+n-15+j};
            for(int q=0;q<2;q++) {
                float v=llr[at[q]];
                observed[q]=(observed[q]<<1)+(v<0?1:0);
                missing[q]=(missing[q]<<1)+(Math.abs(v)<=.05f?1:0);
            }
        }
        expect(missing[0]==field.getErasedFirst() && missing[1]==field.getErasedSecond());
        int d0=Integer.bitCount((observed[0]^field.getAnchor())&~missing[0]);
        int d1=Integer.bitCount((observed[1]^field.getAnchor())&~missing[1]);
        var f=a.getResponse().getFormat();
        expect(d0==f.getFirst() && d1==f.getSecond());
        System.err.println("RAIL "+id+" "+n+" "+field.getFirstCount()+" "+field.getSecondCount()+" "+
            f.getReserveBits()+" "+a.getChanged().size()+" "+a.getFilled().size()+" "+
            a.getAdmitted().size()+" "+maxEnergy);
    }


    // Independent sensor and parity replay. Uses neither the Rust
    // interpolator nor its lookup tables, basis, or position lists.
    private static final class VisibilityReplay {
        static int gfTimesTwo(int value) {
            return (value<<1)^((value&128)==0 ? 0 : 0x11d);
        }
        static boolean masked(int r,int c,int m) {
            int p=r*c;
            return switch(m) {
                case 0 -> (r+c)%2==0;
                case 1 -> r%2==0;
                case 2 -> c%3==0;
                case 3 -> (r+c)%3==0;
                case 4 -> (r/2+c/3)%2==0;
                case 5 -> p%2+p%3==0;
                case 6 -> (p%2+p%3)%2==0;
                default -> ((r+c)%2+p%3)%2==0;
            };
        }
        static List<Integer> zigzag(int n) {
            int version=(n-17)/4;
            int count=version==1?0:version/7+2;
            int step=version==32?26:count==0?0:2*((version*4+2*count+1)/(2*count-2));
            var reserved=new boolean[n*n];
            for(int y=0;y<n;y++)for(int x=0;x<n;x++) {
                reserved[y*n+x]=y==6 || x==6 || y<9 && x<9 || y<9 && x>=n-8 || y>=n-8 && x<9
                    || version>=7 && ((x<6&&y>=n-11)||(y<6&&x>=n-11));
            }
            for(int i=0;i<count;i++)for(int j=0;j<count;j++) {
                if(i==0&&(j==0||j==count-1)||i==count-1&&j==0) continue;
                int r=i==0?6:n-7-(count-i-1)*step;
                int c=j==0?6:n-7-(count-j-1)*step;
                for(int y=r-2;y<=r+2;y++)for(int x=c-2;x<=c+2;x++) reserved[y*n+x]=true;
            }
            List<Integer> cells=new ArrayList<>();
            boolean up=true;
            for(int col=n-1;col>0;col-=2) {
                if(col==6)col--;
                for(int t=0;t<n;t++)for(int dx=0;dx<2;dx++) {
                    int k=(up?n-1-t:t)*n+col-dx;
                    if(!reserved[k])cells.add(k);
                }
                up=!up;
            }
            return cells;
        }
        static void checks(PrefixConflict conflict, int n, int mask, int blocks,
                           float[] before,int[] tier) {
            int ec=conflict.getSyndrome().length;
            List<Integer> stream=zigzag(n);
            int data=stream.size()/8-blocks*ec, shortBlocks=blocks-data%blocks;
            int b=conflict.getBlock();
            int k=data/blocks+(b<shortBlocks?0:1);
            byte[] computed=new byte[ec];
            Set<Integer> prefix=new HashSet<>(), outside=new HashSet<>();
            for(int j=0;j<k+ec;j++){
                int symbol = j>=k ? data+(j-k)*blocks+b : j<data/blocks ? j*blocks+b : j*blocks+(b-shortBlocks);
                for(int l=0;l<8;l++){
                    int i=stream.get(symbol*8+l);
                    boolean value=(before[i]<0f)^masked(i/n,i%n,mask);
                    int parity=0,h=128>>l;
                    for(int q=0;q<ec;q++){
                        parity ^= Integer.bitCount(h&conflict.getWitness()[q]) & 1;
                        if(value)computed[q]^=(byte)h;
                        for(int z=0;z<k+ec-1-j;z++)h=gfTimesTwo(h);
                    }
                    if(before[i]==0f)expect(parity==0);
                    else if(tier[i]<=conflict.getPrefix()){
                        expect(parity==0);
                        prefix.add(i);
                    } else if(parity==1 && tier[i]!=255) outside.add(i);
                }
            }
            expect(Arrays.equals(conflict.getSyndrome(),computed));
            expect(prefix.equals(new HashSet<>(conflict.getCandidates())));
            expect(outside.equals(new HashSet<>(conflict.getOutside())));
        }
        static float[] blur(float[] x,int n){
            float[] y=new float[n*n];
            for(int r=0;r<n;r++)for(int c=0;c<n;c++){
                float a=x[r*n+Math.max(0,c-2)]+x[r*n+Math.min(n-1,c+2)];
                float b=x[r*n+Math.max(0,c-1)]+x[r*n+Math.min(n-1,c+1)];
                y[c*n+r]=(a+4*b+6*x[r*n+c])/16;
            }
            return y;
        }
        static int sub(int i,int j,int n){
            return 3*n*((i/n)*3+j/3)+(i%n)*3+j%3;
        }
        static void verify(String id,VisibilityEvidence field,ApertureEvidence a,
                   int n, float[] llr,byte[] input,int width,int height){
            var response=a.getResponse();
            float sign=response.getModel().equals("dark-screen")?-1f:1f;
            float range=response.getHigh()-response.getLow(),mid=(response.getHigh()+response.getLow())/2;
            int[] support=new int[n*n],tier=new int[n*n];
            float[] energy=new float[n*n*9],before=new float[n*n];
            for(int i=0;i<llr.length;i++){
                float low=Float.MAX_VALUE,high=-low;
                for(int j=0;j<9;j++){
                    float v=field.getTaps()[9*i+j],delta=sign*(v-mid);
                    float z=(response.getResidual()[i]+sign*(v-a.getLuma()[i]))/(.05f*range);
                    energy[sub(i,j,n)]=delta<=0?-1:Math.min(1,z*z);
                    low=Math.min(low,delta);
                    high=Math.max(high,delta);
                }
                int r=i/n,c=i%n;
                if(high< -range/4f)for(int y=Math.max(0,r-1);y<=Math.min(n-1,r+1);y++)
                    for(int x=Math.max(0,c-1);x<=Math.min(n-1,c+1);x++)support[y*n+x]++;
                before[i]=Math.max(-12f,Math.min(12f,sign*(low-range*.125f)*14f/range));
            }
            float[] smoothed=blur(blur(energy,3*n),3*n);
            float[] measured=before.clone();
            int extras=0;
            double error=0;
            ObservationExchange e=field.getExchange();
            var locked=new HashSet<Integer>();
            if(e!=null)for(var sample:e.getSamples()){
                int i=sample.getModule(),j=0;
                expect(sample.getPrevious()==before[i]);
                float low=Float.MAX_VALUE;
                for(var tap:e.positions(a,i)){
                    float v=bilinear(input,width,height,tap);
                    error=Math.max(error,Math.abs(sample.getTaps()[j]-v));
                    low=Math.min(low,sign*(sample.getTaps()[j++]-mid));
                }
                expect(j==8);
                extras+=j;
                float d=low-range*.125f;
                if(d<0f) {
                    measured[i]=Math.max(-12f,Math.min(12f,sign*d*14f/range));
                    expect(sample.getReplacement()==measured[i]);
                    locked.add(i);
                } else expect(sample.getReplacement()==null);
            }
            for(int i=0;i<llr.length;i++) {
                expect(measured[i]==llr[i]);
                expect(support[i]==field.getSupport()[i]);
                float[] window=new float[9];
                for(int j=0;j<9;j++)window[j]=smoothed[sub(i,j,n)];
                Arrays.sort(window);
                float score=.5f*(window[0]+window[1]);
                expect(score==field.getDiscrepancy()[i]);
                tier[i]=before[i]*sign>0f?(int)Math.max(1f,Math.min(254f,1f+126.5f*(1f-score))):255;
                expect((a.getCosts()[i]&255)==(locked.contains(i)?255:tier[i]));
            }
            expect(error<.002);
            if(e!=null) {
                expect(locked.size()==e.getChangedSigns());
                for(var c:e.getConflicts()) checks(c,n,((field.getAnchor()^0x5412)>>10)&7,a.getThresholds().length,before,tier);
            }
            System.err.println("VISIBILITY "+id+" "+llr.length+" "+extras+" "+locked.size()+" "+
                field.getExceptions().size()+" "+(e==null?0:e.getConflicts().size())+" "+error);
        }
    }


    private static void verifyAperture(String id, DecodeTraceSnapshot s, RecoveryTrace trace,
                                        int w, int h, byte[] image) {
        var window=trace.getSearchWindow();
        if(window!=null){
            var c=window.getCarrier();
            System.err.println("SEARCH "+id+" "+window.getStride()+" "+window.getInverted()+
                " "+(c==null ? "-" : c.getK()+","+c.getL())+" "+s.getWinningChannel());
        }
        var boundary=trace.getBoundary();
        if (boundary!=null) {
            int n=s.getQrSize();
            var m=boundary.getModuleToPlane();
            var controls=boundary.getControls();
            int step=n==21?3:4;
            expect(controls.size()%step==0);
            expect(boundary.getQuiet()>=0 && boundary.getQuiet()<=12);
            double delta=0.;
            if(!boundary.getEdgeRefined()) {
                for(int i=controls.size()-step;i<controls.size();i++){
                    var pt=controls.get(i);
                    double x=pt.getModule().getX(), y=pt.getModule().getY();
                    double z=m[6]*x+m[7]*y+m[8];
                    double u=(m[0]*x+m[1]*y+m[2])/z;
                    double v=(m[3]*x+m[4]*y+m[5])/z;
                    delta=Math.max(delta,Math.hypot(u-pt.getPixel().getX(),v-pt.getPixel().getY()));
                }
                expect(delta<0.001);
            }
            System.err.println("BOUNDARY "+id+" "+boundary.getQuiet()+" "+controls.size()+" "+boundary.getEdgeRefined()+" "+delta);
        }
        var rail=trace.getRail();
        var visible=trace.getVisibility();
        var transfer=trace.getTransfer();
        var a=trace.getAperture();
        if(a==null) return;
        var src=a.getSource();
        byte[] input;
        int width=src==null?s.getRectifiedSize():src.getWidth();
        int height=src==null?width:src.getHeight();
        String type;
        if(src==null){
            type="raster";
            input=s.getRectifiedGray();
        }else if(trace.getExposure()!=null && trace.getExposure().getAccepted()){
            type="exposure";
            input=trace.getExposure().getPlane();
        }else {
            type="l0";
            if(w==width && h==height){
                input=image;
            } else if(w/2==width && h/2==height){
                input=new byte[width*height];
                type="half";
                for(int y=0;y<height;y++)for(int x=0;x<width;x++){
                    int idx=2*y*w+2*x;
                    int sum=(image[idx]&255)+(image[idx+1]&255)+(image[idx+w]&255)+(image[idx+w+1]&255);
                    input[y*width+x]=(byte)((sum+2)>>2);
                }
            }else{
                System.err.println("UNSUPPORTED_APERTURE "+id+" dimensions");
                return;
            }
            if(window!=null && window.getInverted()){
                type+="-complement";
                input=input.clone();
                for(int i=0;i<input.length;i++) input[i]=(byte)~input[i];
            }
        }
        if(width<=0 || height<=0 || width*height!=input.length){
            System.err.println("UNSUPPORTED_APERTURE "+id+" raster");
            return;
        }
        double error=0, pos=0;
        var response=a.getResponse();
        float[] taps=new float[9];
        for(int i=0; i<a.getCenters().size();i++){
            int j=0;
            float sum=0;
            for(var tap:a.samples(i)) {
                taps[j]=bilinear(input,width,height,tap);
                sum+=taps[j++];
            }
            expect(j==9);
            error=Math.max(error,Math.abs(sum/9f-a.getLuma()[i]));
            if(visible!=null) {
                for(int q=0; q<9; ++q)
                    error=Math.max(error,Math.abs(taps[q]-visible.getTaps()[9*i+q]));
            }
            if(rail!=null) {
                for(int q=0; q<9; ++q)
                    error=Math.max(error,Math.abs(taps[q]-rail.getTaps()[9*i+q]));
            }
            if(transfer!=null) {
                for(int q=0; q<9; ++q)
                    error=Math.max(error,Math.abs(taps[q]-transfer.getTaps()[9*i+q]));
                int k=trace.inputIndex(i,s.getTransposed());
                float measured=Math.max(-8f,Math.min(8f,5f*transfer.getRestored()[i]));
                expect(Float.floatToIntBits(measured)==Float.floatToIntBits(s.getSoftLlr()[k]));
            }
            if(response!=null && !response.getTails().isEmpty()){
                Arrays.sort(taps);
                var t=response.getTails().get(i);
                error=Math.max(error,Math.abs(taps[1]-t.getFirst()));
                error=Math.max(error,Math.abs(taps[7]-t.getSecond()));
            }
            if(src!=null && s.getModuleCenters().length!=0){
                var pt=a.measuredCenter(i);
                int k=trace.inputIndex(i,s.getTransposed());
                double x=(pt.getX()+.5)*w/width-.5, y=(pt.getY()+.5)*h/height-.5;
                pos=Math.max(pos,Math.hypot(s.getModuleCenters()[2*k]-x,s.getModuleCenters()[2*k+1]-y));
            }
        }
        System.err.println("APERTURE "+id+" "+a.getCenters().size()+" "+type+" "+
            (response==null?"phase":response.getModel())+" "+error+" "+pos);
        expect(error < 0.002 && pos < 0.002);
        if(rail!=null || visible!=null) {
            float[] llr=new float[a.getLuma().length];
            for(int i=0;i<llr.length;i++) llr[i]=s.getSoftLlr()[trace.inputIndex(i,s.getTransposed())];
            if(rail!=null) checkRail(id,rail,a,s.getQrSize(),llr);
            if(visible!=null) VisibilityReplay.verify(id,visible,a,s.getQrSize(),llr,input,width,height);
        }
        if(transfer!=null){
            int n=s.getQrSize(), side=transfer.getSide();
            // Adjoint check on the received estimate. No repeated solution.
            var x=transfer.getRestored();
            var wts=transfer.getWeights();
            double energy=0, denom=0, residual=0;
            for(float z:wts)energy+=z*(double)z;
            double[] g=new double[n*n], rhs=new double[n*n];
            for(int i=0;i<n*n;i++){
                for(int p=0;p<9;p++){
                    double raw=transfer.getTaps()[9*i+p]-transfer.getPedestal();
                    double white=raw;
                    for(int j=0;j<side*side;j++){
                        int r=i/n+j/side-side/2, c=i%n+j%side-side/2;
                        double wj=wts[9*j+p];
                        raw-=wj*(r<0||r>=n||c<0||c>=n?1.:x[r*n+c]);
                        white-=wj;
                    }
                    for(int j=0;j<side*side;j++){
                        int r=i/n+j/side-side/2, c=i%n+j%side-side/2;
                        if(r<0||r>=n||c<0||c>=n)continue;
                        g[r*n+c]+=wts[9*j+p]*raw/energy;
                        rhs[r*n+c]+=wts[9*j+p]*white/energy;
                    }
                }
            }
            for(int i=0;i<n*n;i++){
                residual+=Math.pow(g[i]-transfer.getDamping()*x[i],2);
                denom+=Math.pow(rhs[i]-transfer.getDamping(),2);
            }
            double exact=Math.sqrt(residual/denom);
            double discrepancy=Math.abs(exact-transfer.getResidual());
            System.err.println("TRANSFER "+id+" "+side+" "+n+" "+transfer.getPilots().size()+" "+exact+" "+discrepancy);
            expect(discrepancy<1e-4);
        }
    }


    public static void main(String[] args) throws Exception {
        int ms = Integer.parseInt(args[1]);
        var policy = ObservationPolicy.valueOf(args[2]);
        boolean full = args.length > 3 && args[3].equals("full");
        System.out.println("key\thit\twrong\tchannel\telapsed_us\tqr\tllr_crc\tcenter_crc\tbytes\tintervals\tdecisions\tseeds\trings\tcorners\trevised\tsurface\ttemporal\tjoins\ttrials\trows\tmeasurements\tshifted\tinherited\tfailed_metric\tpattern_trials\talignment\tpattern_wins");
        for (String line : Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8)) {
            String[] p = line.split("\t");
            int w = Integer.parseInt(p[3]), h = Integer.parseInt(p[4]);
            byte[] image = new byte[w*h];
            try (var file = new java.io.RandomAccessFile(p[1],"r")) {
                file.seek(Long.parseLong(p[2]));
                file.readFully(image);
            }
            try (var engine = new QristalEngine(16384,policy)) {
                long t=System.nanoTime();
                DecodeResult out=engine.decodeByteArray(image,w,h,w,1,PixelFormat.GRAY8,
                    new DecodeOptions(ms,1,full,false,false,true));
                long elapsed=(System.nanoTime()-t+999)/1000;
                var s=Objects.requireNonNull(out.getTrace());
                expect(s.getWireRevision()==2);
                RecoveryTrace trace=Objects.requireNonNull(s.getRecovery());
                trace.validate();
                byte[] receipt=trace.toByteArray();
                RecoveryTrace replay=RecoveryTrace.Companion.fromByteArray(receipt,s.getQrSize());
                expect(Arrays.equals(receipt,replay.toByteArray()));
                expect(Objects.equals(trace.getOrderedFormat(),replay.getOrderedFormat()));
                var tangent = replay.getAperture();
                if (tangent != null && tangent.getPhase() != null) {
                    expect((tangent.getCosts().length > 0) == (replay.getOrderedFormat() != null));
                }
                expect(replay.getSchedule().getDecisions().size()==trace.getSchedule().getDecisions().size());
                verifyAperture(p[0],s,replay,w,h,image);
                var registration=replay.getEdgeFit();
                if (registration!=null) {
                    expect(registration.equals(trace.getEdgeFit()));
                    int size=s.getQrSize()*s.getQrSize();
                    expect(size>0 && registration.getInitialCenters().size()==size);
                    expect(registration.getInitialLlr().size()==size);
                    expect(s.getModuleCenters().length==2*size && s.getSoftLlr().length==size);
                    expect(s.getSampling()==SamplingSource.ADAPTIVE);
                    expect(registration.getAfter()<registration.getBefore());
                    double shift=0;
                    for (int i=0;i<size;i++) {
                        int j=replay.inputIndex(i,s.getTransposed());
                        var first=registration.getInitialCenters().get(i);
                        shift=Math.max(shift,Math.hypot(s.getModuleCenters()[2*j]-first.getX(),
                            s.getModuleCenters()[2*j+1]-first.getY()));
                    }
                    expect(shift>0 && Double.isFinite(shift));
                    System.err.println("EDGE "+p[0]+" "+registration.getSourceChannel()+" "+
                        registration.getBefore()+" "+registration.getAfter()+" "+shift);
                }
                if (replay.getCrease()!=null) {
                    var fit=replay.getCrease();
                    int n=s.getQrSize();
                    expect(n>=25 && s.getModuleCenters().length==2*n*n);
                    double diff=0, luma=0;
                    for (int i=0;i<n*n;i++){
                        var q=Objects.requireNonNull(fit.getFitted().project(i%n+.5,i/n+.5,n));
                        int j=replay.inputIndex(i,s.getTransposed());
                        var pilot=registration==null?null:registration.getInitialCenters().get(i);
                        double x=pilot==null?s.getModuleCenters()[j*2]:pilot.getX();
                        double y=pilot==null?s.getModuleCenters()[j*2+1]:pilot.getY();
                        diff=Math.max(diff,Math.hypot(x-q.getX(),y-q.getY()));
                    }
                    // Only a direct, full-scale, non-inverted input is
                    // comparable to the raw image in this manifest.
                    boolean direct=args.length>4 && args[4].equals("direct-raw");
                    if(direct) for (var tap:fit.getTaps()) {
                        double a=bilinear(image,w,h,tap.getSensor());
                        luma=Math.max(luma,Math.abs(a-tap.getLuma()));
                    }
                    System.err.println("CREASE "+p[0]+" "+n+" "+fit.getTrials()+" "+fit.getRank()+" "+diff+" "+(direct?luma:"uncompared")+" "+
                        (fit.getPins()==null?"none":fit.getPins().getSelected())+" "+fit.getTransferred()+
                        " "+fit.getFitUs()+" "+fit.getSearchUs()+" "+fit.getRefineUs());
                    expect(diff<0.001 && luma<0.001);
                }
                if (trace.getCells()!=null) {
                    var cells = Objects.requireNonNull(replay.getCells());
                    var sources = cells.getSources();
                    expect(sources.size()==trace.getCells().getSources().size());
                    expect(s.getSoftLlr().length==s.getQrSize()*s.getQrSize());
                    for (int j=0;j<s.getSoftLlr().length;j++) {
                        int addr=trace.inputIndex(j,s.getTransposed());
                        expect(Float.floatToIntBits(cells.combinedLlr(addr))==Float.floatToIntBits(s.getSoftLlr()[j]));
                        if (cells.getWidth()!=w || cells.getHeight()!=h) continue;
                        for (int q=0;q<sources.size();q++) {
                            var box=cells.footprint(q,addr);
                            long sum=0;
                            for (int yy=box.getTop();yy<box.getBottom();yy++)
                                for (int xx=box.getLeft();xx<box.getRight();xx++) sum+=image[yy*w+xx]&255;
                            int area=(box.getBottom()-box.getTop())*(box.getRight()-box.getLeft());
                            float signal=((float)sum/area-127.5f)/22.0f;
                            expect(signal==sources.get(q).getInput()[addr]);
                            if (q==0) {
                                expect(s.getModuleCenters()[2*j]==(float)box.getCx());
                                expect(s.getModuleCenters()[2*j+1]==(float)box.getCy());
                            }
                        }
                    }
                    System.err.println("GRID "+p[0]+" "+sources.size()+" "+s.getQrSize()+" "+s.getWinningChannel()+" "+(cells.getWidth()==w&&cells.getHeight()==h));
                }
                var metric=trace.getMetric();
                expect(Objects.equals(metric,replay.getMetric()));
                expect(Objects.equals(trace.getMetrics(),replay.getMetrics()));
                int shifted=0;
                if (metric!=null) {
                    var detail=Objects.requireNonNull(metric.getFrames());
                    expect(detail.getSites().size()==metric.getSites().size());
                    var vertices=trace.getAddresses().getCorners();
                    for(var v:vertices) {
                        var row=metric.getSites().get(v.getVertex());
                        expect(row.getAfter().equals(v.getSource()));
                        if (!row.getBefore().equals(row.getAfter())) shifted++;
                    }
                }
                for(var decision:trace.getSchedule().getDecisions()){
                    var trial=decision.getFailedRead();
                    if(trial!=null) for(var row:trial.getRevision().getRows()) expect(row.oddPairing());
                }
                var r=trace.getRevision();
                if(r!=null) for(CheckRow row:r.getRows()) expect(row.oddPairing());
                expect(Objects.equals(trace.getProjectionWork(), replay.getProjectionWork()));
                expect(Objects.equals(trace.getGraphSteps(), replay.getGraphSteps()));
                expect(Objects.equals(trace.getObservationRoutes(), replay.getObservationRoutes()));
                expect(Objects.equals(trace.getAdmissionLog(), replay.getAdmissionLog()));
                var patterns=trace.getPatternTrials();
                int fits=0, alignments=0, accepted=0;
                if(patterns!=null){
                    var copied=Objects.requireNonNull(replay.getPatternTrials());
                    expect(copied.size()==patterns.size());
                    for(int index=0;index<patterns.size();index++){
                        var fit=patterns.get(index);
                        if(fit==null) {expect(copied.get(index)==null);continue;}
                        fits++;
                        expect(copied.get(index).getPatterns().equals(fit.getPatterns()));
                        for(var measure:fit.getPatterns()) if(measure.getWidth()==5) alignments++;
                        if(fit.getAccepted()){
                            accepted++;
                            expect(fit.getSize()==trace.getSize());
                            expect(Objects.requireNonNull(trace.getAddresses()).getCorners().size()==fit.getRetained());
                        }
                    }
                }
                if("lattice-anchored-chords".equals(s.getWinningChannel())) expect(accepted==1);
                var exposure=trace.getExposure();
                boolean opticalWinner=s.getWinningChannel()!=null && s.getWinningChannel().startsWith("motion-");
                expect(opticalWinner == (exposure!=null && exposure.getAccepted()));
                if(exposure!=null) {
                    var observed=Objects.requireNonNull(replay.getExposure());
                    expect(exposure.getTaps().equals(observed.getTaps()));
                    expect(Arrays.equals(exposure.getPlane(),observed.getPlane()));
                    int area=exposure.getWidth()*exposure.getHeight();
                    for(int pixel=0;pixel<area;pixel++){
                        int x=pixel%exposure.getWidth(), y=pixel/exposure.getWidth();
                        expect((exposure.getPlane()[pixel]&255)==observed.recomputeAt(image,x,y));
                    }
                    System.err.println("exposure "+p[0]+" "+area+" "+opticalWinner);
                }
                boolean hit=!out.getSymbols().isEmpty();
                int wrong=0;
                if(hit){
                    expect(out.getSymbols().size()==1 && s.getQrSize()>0 && trace.getPose()!=null);
                    expect(s.getQrSize()*s.getQrSize()==s.getSoftLlr().length);
                    expect(s.getRectifiedGray().length==0 || s.getSampling()==SamplingSource.RECTIFIED);
                    var sym=out.getSymbols().get(0);
                    if(p[5].equals("-") || !Arrays.equals(sym.getRawBytes(),HexFormat.of().parseHex(p[5]))) wrong++;
                } else expect(s.getManifold()==null && s.getQrSize()==0 && trace.getPose()==null);
                System.out.printf(Locale.ROOT,"%s\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d%n",
                    p[0],hit?1:0,wrong,s.getWinningChannel(),elapsed,s.getQrSize(),
                    crc(s.getSoftLlr()),crc(s.getModuleCenters()),receipt.length,
                    trace.getSchedule().getIntervals().size(),trace.getSchedule().getDecisions().size(),
                    trace.getPose()==null?0:trace.getPose().getSeeds().size(),
                    trace.getPose()==null?0:trace.getPose().getRings().size(),
                    trace.getAddresses()==null?0:trace.getAddresses().getCorners().size(),
                    r==null?0:1, trace.getSurface()==null?0:1,trace.getTemporal()==null?0:1,
                    trace.getSchedule().getDecisions().stream().filter(x->x.getJoin()!=null).count(),
                    trace.getSchedule().getDecisions().stream().mapToInt(DecisionRecord::getNoHitReads).sum(),
                    trace.getSchedule().getDecisions().stream().map(DecisionRecord::getFailedRead).filter(Objects::nonNull)
                        .mapToInt(f->f.getRevision().getRows().size()).sum(),
                    trace.getMetrics()==null?0:trace.getMetrics().stream().filter(m->m.getDecision()!=null).count(),
                    shifted,metric!=null && metric.getInherited()?1:0,
                    trace.getMetrics()==null?0:trace.getMetrics().stream().filter(m->m.getFailed()!=null).count(),fits,alignments,accepted);
            }
        }
    }
}
