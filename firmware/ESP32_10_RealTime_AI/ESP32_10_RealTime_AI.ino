/* Offline prototype: preserve verified Flash model. No formatting, network or retraining. */
#include <Arduino.h>
#include <Wire.h>
#include <LittleFS.h>
#include <esp_heap_caps.h>
#include <mbedtls/md.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include "fall_rf_runtime.h"
#include "edge_pipeline.h"
#include "golden_features.h"
struct CalStats;
constexpr size_t MODEL_BYTES=1453084;
constexpr double LOCKED_THRESHOLD=0.3224545942621212;
const char* EXPECTED_SHA="1a6c6a587cd9931cf09fb5968c0d008038fc4961e23387204fa66987d5d68ab6";
const char* FEATURE_SHA="9dd16a08833ce523b086d641b8d387cd78fd19dff4df1b2ec20052910840413b";
const char* ACTIVE="/fall_rf_v1.bin";
uint8_t* modelBlob=nullptr;
FallRFModel model={};
bool loadVerified(const char* path) {
  File f = LittleFS.open(path, "r");
  if (!f || f.size() != MODEL_BYTES) { if(f) f.close(); return false; }
  uint8_t* blob = (uint8_t*)heap_caps_malloc(MODEL_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!blob) { f.close(); Serial.println("PSRAM ALLOCATION: FAIL"); return false; }
  size_t total=0;
  while (total < MODEL_BYTES) {
    size_t n = f.read(blob+total, min((size_t)4096, MODEL_BYTES-total));
    if (!n) break;
    total += n;
    if (total % 65536 == 0) delay(1);
  }
  f.close();
  if (total != MODEL_BYTES) { heap_caps_free(blob); return false; }
  unsigned char digest[32];
  const mbedtls_md_info_t* md = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
  if (!md || mbedtls_md(md, blob, MODEL_BYTES, digest) != 0) { heap_caps_free(blob); return false; }
  char hex[65];
  for(int i=0;i<32;i++) snprintf(hex+2*i,3,"%02x",(unsigned)digest[i]);
  Serial.printf("SHA256: %s\n", hex);
  if (!String(hex).equalsIgnoreCase(EXPECTED_SHA)) {
    Serial.println("SHA256: FAIL"); heap_caps_free(blob); return false;
  }
  Serial.println("SHA256: PASS");
  FallRFModel candidate = {};
  int rc=fall_rf_init(&candidate, blob, MODEL_BYTES);
  if (rc != 0 || candidate.threshold != LOCKED_THRESHOLD || candidate.node_count != 51827 || candidate.leaf_count != 51977) {
    Serial.printf("FALLRF parser: FAIL (%d)\n",rc); heap_caps_free(blob); return false;
  }
  // Header chua SHA-256 cua thu tu feature (offset 72).
  char fh[65];
  for(int i=0;i<32;i++) snprintf(fh+2*i,3,"%02x",(unsigned)blob[72+i]);
  if (!String(fh).equalsIgnoreCase(FEATURE_SHA)) { heap_caps_free(blob); return false; }
  modelBlob=blob; model=candidate;
  Serial.println("FALLRF PARSER + PSRAM: PASS");
  return true;
}
void releaseModel() {
  if(modelBlob) heap_caps_free(modelBlob);
  modelBlob=nullptr; model=FallRFModel{};
}


constexpr uint8_t MPU=0x68;
const double ACC_BIAS[3]={0.046734,-0.022386,0.105458};
const double ACC_GAIN[3]={0.994629,1.003590,1.010856};
double gyroBias[3]={};
// Candidate identity mapping; change only after confirming body mounting and dataset conventions.
const int AXIS[6]={0,1,2,3,4,5};
const int SIGN[6]={1,1,1,1,1,1};
constexpr uint32_t GAP_US=7500;
constexpr unsigned CAL_N=6000;
bool writeReg(uint8_t reg,uint8_t v){Wire.beginTransmission(MPU);Wire.write(reg);Wire.write(v);return Wire.endTransmission()==0;}
bool readReg(uint8_t reg,uint8_t* p,size_t n){Wire.beginTransmission(MPU);Wire.write(reg);if(Wire.endTransmission(false)!=0)return false;if(Wire.requestFrom(MPU,n)!=n)return false;for(size_t i=0;i<n;i++)p[i]=Wire.read();return true;}
int16_t i16(const uint8_t* p){return (int16_t)(((uint16_t)p[0]<<8)|p[1]);}
bool initIMU(){uint8_t id=0;if(!readReg(0x75,&id,1)||id!=0x68)return false;if(!writeReg(0x6B,1))return false;delay(100);return writeReg(0x6C,0)&&writeReg(0x1A,2)&&writeReg(0x19,4)&&writeReg(0x1B,0x18)&&writeReg(0x1C,0x18)&&writeReg(0x37,0)&&writeReg(0x38,1);}
// 1 = sample, 0 = not ready, -1 = I2C error.
int readSample(float x[6],uint32_t& us){uint8_t s,b[14];if(!readReg(0x3A,&s,1))return -1;if(!(s&1))return 0;us=micros();if(!readReg(0x3B,b,14))return -1;for(int c=0;c<3;c++){x[c]=i16(b+2*c)/2048.0f;x[c+3]=i16(b+8+2*c)/16.4f;}return 1;}
void accelCal(const float raw[6],double a[3]){for(int c=0;c<3;c++)a[c]=(raw[c]-ACC_BIAS[c])/ACC_GAIN[c];}
void physical(const float raw[6],float p[6]){double a[3];accelCal(raw,a);float v[6];for(int c=0;c<3;c++){v[c]=(float)a[c];v[c+3]=(float)(raw[c+3]-gyroBias[c]);}for(int c=0;c<6;c++)p[c]=SIGN[c]*v[AXIS[c]];}
struct CalStats{double mean[6]={},m2[6]={},norm=0;unsigned n=0,errors=0,gaps=0;uint32_t first=0,last=0;};
bool calBlock(CalStats& st);
bool calBlock(CalStats& st){uint32_t start=millis();while(st.n<CAL_N && millis()-start<45000UL){float raw[6];uint32_t t=0;int r=readSample(raw,t);if(r<=0){if(r<0)st.errors++;delay(1);continue;}if(st.n==0)st.first=t;else if(t-st.last>GAP_US)st.gaps++;st.last=t;double a[3];accelCal(raw,a);double v[6]={a[0],a[1],a[2],raw[3],raw[4],raw[5]};++st.n;for(int c=0;c<6;c++){double d=v[c]-st.mean[c];st.mean[c]+=d/st.n;st.m2[c]+=d*(v[c]-st.mean[c]);}st.norm+=sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);}
  double hz=st.n>1&&st.last!=st.first?(st.n-1)*1000000.0/(st.last-st.first):0;
  bool ok=st.n==CAL_N&&st.errors==0&&st.gaps==0&&hz>=195&&hz<=205&&fabs(st.norm/CAL_N-1.0)<=0.03;
  Serial.printf("Calibration samples=%u hz=%.3f errors=%u gaps=%u norm=%.6f\n",st.n,hz,st.errors,st.gaps,st.norm/CAL_N);
  for(int c=0;c<6;c++){double sd=st.n?sqrt(fmax(0.0,st.m2[c]/st.n)):INFINITY;Serial.printf("ch%d mean=%.6f std=%.6f\n",c,st.mean[c],sd);if(sd>(c<3?0.03:0.8))ok=false;if(c>=3&&fabs(st.mean[c])>20.0)ok=false;}
  return ok;
}
bool calibrateGyro(){CalStats a,b;Serial.println("GYRO CALIBRATION: keep still (6000 samples)");if(!calBlock(a))return false;Serial.println("GYRO VERIFICATION: keep still (new 6000 samples)");if(!calBlock(b))return false;for(int c=0;c<3;c++){double residual=b.mean[c+3]-a.mean[c+3];Serial.printf("gyro bias %d=%.9f residual=%.9f\n",c,a.mean[c+3],residual);if(fabs(residual)>0.1)return false;}for(int c=0;c<3;c++)gyroBias[c]=a.mean[c+3];return true;}
// One producer owns I2C and ring; consumer owns inference. Queue copies each full window.
struct Window {float x[edge::N][edge::C]; uint32_t firstSeq,lastSeq,firstUs,lastUs,errors,gaps,drops,created;};
static edge::Ring ring;
static QueueHandle_t windows=nullptr;
static Window outgoing, incoming;
static uint32_t times[edge::N];
static bool running=false;
static bool selfTest(){static edge::Ring r;r.reset();static float x[edge::N][edge::C];float f[edge::F];int w=0;double maxErr=0;for(int i=0;i<300;i++){float p[6],z[6];edge::testPhysical(i,p);edge::normalize(p,z);if(r.push(z)){if(w>=2||i!=199+w*100)return false;r.snapshot(x);if(!edge::features(x,f))return false;for(int j=0;j<34;j++){double err=fabs((double)f[j]-GOLDEN[w][j]);if(err>maxErr)maxErr=err;if(err>1e-6+2e-6*fabs(GOLDEN[w][j]))return false;}double s=fall_rf_score(&model,f,34);if(!isfinite(s)||s<0||s>1)return false;Serial.printf("SELFTEST window=%d score=%.17g\n",w,s);++w;}}Serial.printf("SELFTEST windows=%d max_feature_error=%.9g\n",w,maxErr);return w==2;}
void samplingTask(void*){uint32_t seq=0,last=0,errors=0,gaps=0,drops=0;bool haveLast=false;
  for(;;){float raw[6],p[6],z[6];uint32_t t=0;int r=readSample(raw,t);
    if(r<0){++errors;ring.reset();haveLast=false;delay(1);continue;}
    if(r==0){if(haveLast&&micros()-last>GAP_US){++gaps;ring.reset();haveLast=false;}delay(1);continue;}
    if(haveLast&&t-last>GAP_US){++gaps;ring.reset();}last=t;haveLast=true;++seq;
    physical(raw,p);edge::normalize(p,z);times[ring.next]=t;
    if(ring.push(z)){ring.snapshot(outgoing.x);outgoing.firstSeq=seq-edge::N+1;outgoing.lastSeq=seq;outgoing.firstUs=times[ring.next];outgoing.lastUs=t;outgoing.errors=errors;outgoing.gaps=gaps;outgoing.drops=drops;outgoing.created=micros();if(xQueueSend(windows,&outgoing,0)!=pdTRUE)++drops;}
    // Yield without delaying each successful sample by a full tick.
    taskYIELD();
  }
}
void setup(){Serial.begin(115200);delay(1500);Serial.println("\n===== ESP32_10 REALTIME AI V1 =====");
  if(!LittleFS.begin(false)){Serial.println("FLASH MOUNT FAIL - DO NOT FORMAT");return;}
  if(!loadVerified(ACTIVE)){Serial.println("CACHE FAIL - DO NOT ERASE OR FORMAT");return;}
  Serial.println("CACHE HIT: MODEL READY PASS");
  if(!selfTest()){Serial.println("PIPELINE SELFTEST: FAIL");return;}Serial.println("PIPELINE SELFTEST: PASS");
  Wire.begin(8,9);Wire.setClock(400000);Wire.setTimeOut(20);
  if(!initIMU()){Serial.println("MPU INIT: FAIL");return;}Serial.println("MPU INIT: PASS");
  Serial.println("Warm-up 120 seconds. Keep sensor STILL until AI READY.");delay(120000);
  if(!calibrateGyro()){Serial.println("GYRO CALIBRATION: FAIL - keep still and press RST; AI NOT READY");return;}
  Serial.println("GYRO CALIBRATION: PASS");windows=xQueueCreate(2,sizeof(Window));if(!windows){Serial.println("QUEUE FAIL");return;}
  if(xTaskCreatePinnedToCore(samplingTask,"imu200",4096,nullptr,2,nullptr,0)!=pdPASS){Serial.println("TASK FAIL");return;}
  running=true;Serial.println("AI READY - offline prototype, no alarm/backend yet");
}
void loop(){if(!running){delay(1000);return;}
  if(xQueueReceive(windows,&incoming,pdMS_TO_TICKS(1000))!=pdTRUE){Serial.println("NO WINDOW: sensor gaps or I2C failure");return;}
  uint32_t started=micros(), queueUs=started-incoming.created;float f[34];
  if(!edge::features(incoming.x,f)){Serial.println("FEATURE FAIL");return;}
  uint32_t mid=micros();double score=fall_rf_score(&model,f,34);uint32_t end=micros();
  if(!isfinite(score)||score<0||score>1){Serial.println("INFERENCE FAIL");return;}
  double hz=199000000.0/(incoming.lastUs-incoming.firstUs);
  if(hz<195||hz>205){Serial.printf("WINDOW TIMING FAIL hz=%.3f\n",hz);return;}
  Serial.printf("WIN %lu..%lu hz=%.3f gaps=%lu i2c=%lu drops=%lu queue_us=%lu feat_us=%lu rf_us=%lu score=%.9f %s\n",(unsigned long)incoming.firstSeq,(unsigned long)incoming.lastSeq,hz,(unsigned long)incoming.gaps,(unsigned long)incoming.errors,(unsigned long)incoming.drops,(unsigned long)queueUs,(unsigned long)(mid-started),(unsigned long)(end-mid),score,score>=model.threshold?"FALL":"NOT_FALL");
}
