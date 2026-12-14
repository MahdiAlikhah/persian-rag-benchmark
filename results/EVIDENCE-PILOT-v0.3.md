# Evidence pilot v0.3 - annotation review copy

LLM-proposed (openai/gpt-6-luna via BACKUP_LLM, temp 0), not human-verified.
Machine file: evidence-pilot-v0.3.json

# Evidence pilot annotations (LLM-proposed, for review)

## 5471489#0 [single] (1 slot(s))
Q: رهبر کاتولیکهای جهان کیست؟
  required: ALT[6837#4,2430229#1] :: آرژانتین | کیریل یکم
  reason: Both documents identify Pope Francis as the leader of Catholics worldwide.

## 3312802#0 [single] (1 slot(s))
Q: اتاق بازرگانی ایراندر چه سالی تاسیس شد؟
  required: ALT[1828977#0,4841278#0] :: اتاق تجارت تهران | اتاق بازرگانی، صنایع، معادن و کشاورزی تهران
  reason: Both documents give the predecessor chamber’s founding year as 1305 and state it later became the Iran Chamber of Commerce.

## 2567016#0 [single] (1 slot(s))
Q: علت نامگذاری سفره ماهی به این نام چیست؟
  required: 309748#4 :: سفره‌ماهی
  excluded: 4905934#2 (سست‌ماهی)
  reason: The stingray is named for its triangular appearance; the other document explains the name of a different fish.

## 1588758#0 [single] (1 slot(s))
Q: واکنش‌های شیمیایی گرماده چگونه ایجاد نی شوند؟
  required: 354055#1 :: واکنش گرماده
  excluded: 19683#14 (واکنش شیمیایی)
  reason: The exothermic-reaction document explains how these reactions release heat as reactants form lower-energy products.

## 5909970#0 [single] (1 slot(s))
Q: خورشید از چه گازهایی تشکیل شدهاست؟
  required: 5331896#2 :: برجستگی خورشیدی
  excluded: 756210#0 (غول گازی)
  reason: The solar-prominence document identifies hydrogen and helium, while the gas-giant document is about planets.

## 3655923#0 [single] (1 slot(s))
Q: عرض جغرافیایی ایران چیست؟
  required: ALT[395346#3,6369#16] :: اقلیم | جغرافیای ایران
  reason: Both documents provide Iran’s latitude range of 25°–40° north.

## 4394914#0 [single] (1 slot(s))
Q: شهرستان گرمی چند روستا دارد؟
  required: 8955#97 :: شهرستان گرمی
  excluded: 316273#0 (شهرستان گرمه)
  reason: The Germi document is the only one about the county asked about; the other document concerns the different county of Garmeh.

## 558636#0 [single] (1 slot(s))
Q: دلفین ها در چه آبهایی زندگی میکنند؟
  required: 27458#61 :: دلفین
  excluded: 1796#40 (خلیج فارس)
  reason: Document 27458#61 fully describes the waters and habitats where dolphins live; the other document only gives a regional example.

## 5830156#0 [single] (1 slot(s))
Q: جلوهای ویژه در سینما و تلویزیون گه کاربردی دارد؟
  required: 308897#60 :: فهرست اصطلاحات سینمایی و تئاتر
  excluded: 238615#2 (جلوه‌های ویژه)
  reason: The document directly explains what special effects are used to portray and gives examples; the other document describes how practical effects are made.

## 5184732#0 [single] (1 slot(s))
Q: برندگان مسابقه تلنگ بر چه اساسی انتخاب می شوند؟
  required: ALT[5156660#2,651522#1] :: پرشیاز گات تلنت | امریکاز گات تلنت
  reason: Both documents state that contestants advance based on judges’ votes, which is the selection basis they provide.

## 5879026#0 [MULTI] (2 slot(s))
Q: ولادیمیر لنین که بود و در چه سالی متولد شد؟
  required: 10927#0 :: ولادیمیر لنین
  required: 10924#3 :: فهرست رهبران اتحاد جماهیر شوروی سوسیالیستی
  reason: The biography identifies Lenin, while the other document gives his age and death year, from which his birth year can be inferred.

## 228648#0 [single] (1 slot(s))
Q: چرا دین بهایی در ایران با رسمیت شناخته نشده است؟
  required: 5405025#24 :: نقض حقوق اقلیت‌ها در جمهوری اسلامی ایران
  excluded: 5405025#54 (نقض حقوق اقلیت‌ها در جمهوری اسلامی ایران)
  reason: Document 5405025#24 directly explains that the government views Bahá’í as a deviation from Islam and apostasy, which is why it is not recognized.

## 4426550#0 [single] (1 slot(s))
Q: فرایند لعاب کاری صنعتی چه مراحلی دارد؟
  required: 4426550#5 :: لعاب پرسلین صنعتی
  excluded: 3373981#35 (ارزیابی چرخه عمر)
  reason: The industrial glazing document lists the process stages; the other document describes life-cycle assessment.

## 1586454#0 [EMPTY] (0 slot(s))
Q: روستای وردیج در چه منطقه آب و هوایی قرار دارد؟
  excluded: 211546#1 (دراز (زابل)), 286475#1 (دهستان رودقات)
  reason: Neither document provides climate information about the village; unanswerable from judged set.

## 4803487#0 [MULTI] (2 slot(s))
Q: کنترل کیفیت در صنایع غذایی چه تاثیری دارد؟
  required: 5317701#8 :: علوم غذایی
  required: 7319#0 :: کنترل کیفیت
  reason: The documents provide complementary effects: preventing foodborne illness and ensuring product quality and customer acceptance.

## 4860306#0 [MULTI] (2 slot(s))
Q: شبه اندام‌های مغزی چه کاربردهای بالقوه ای دارند؟
  required: 4860306#0 :: شبه‌اندام مغزی
  required: 4860306#2 :: شبه‌اندام مغزی
  excluded: 5907626#37 (فراماده فوتونی)
  reason: The two brain-organoid passages together cover disease and brain research as well as development, drug testing, and patient-specific studies.

## 142940#0 [MULTI] (3 slot(s))
Q: از پوست گاو چه استفاده هایی می شود؟
  required: 225954#8 :: پیشینه کاغذ
  required: 324281#30 :: آریایی
  required: 737859#4 :: گیوه‌بافی
  reason: Together, the documents cover writing material, clothing and bedding, leather straps, and parts of traditional footwear.

## 156584#0 [single] (1 slot(s))
Q: نویسنده کتاب مکاشفهٔ یوحنا چه کسی است؟
  required: ALT[156584#0,2418662#0,288430#1] :: مکاشفه یوحنا | یوحنای انجیلی | یوحنا
  reason: Each document identifies John as the author or attributed author of Revelation.

## 4314332#0 [single] (1 slot(s))
Q: کشتی های باربری قابلیت حمل چه مقدار بار را دارند؟
  required: 504706#0 :: کشتی کانتینری
  excluded: 2466463#4 (ککو), 535334#4 (ایرباس بلوگا)
  reason: The container-ship document directly gives a cargo capacity of up to 19,000 containers; the other documents describe a historical example or an aircraft.

## 5381475#0 [single] (1 slot(s))
Q: آهنگساز ترانه خلیج فارس کیست؟
  required: ALT[3526518#0,41653#0,955398#0] :: خلیج فارس در موسیقی | محمد شمس | خلیج فارس (ترانه)
  reason: Each document identifies Mohammad Shams as the composer of the song.

## 782998#0 [MULTI] (2 slot(s))
Q: مسجد جامع تهران در چه سالی ساخته شده است؟
  required: 4923811#2 :: مسجد جامع بازار تهران
  required: 4923811#3 :: مسجد جامع بازار تهران
  excluded: 9137#2 (مسجد شاه (تهران))
  reason: The exact construction date is unknown, and the map evidence gives the available approximate date for the mosque’s current prayer halls.

## 5868464#0 [single] (1 slot(s))
Q: کرکس سیاه از تیره کدام پرندگان است؟
  required: 438965#0 :: کرکس سیاه
  excluded: 322715#4 (کرکس), 5846760#0 (کرکس سیاه (سرده))
  reason: Document 438965#0 directly identifies the black vulture as belonging to the New World vulture family.

## 5061459#0 [single] (1 slot(s))
Q: قلعه رودخان در کدام استان قرار دارد؟
  required: 7569#14 :: فومن
  excluded: 1543040#0 (روستای قلعه‌رودخان), 1610379#0 (قلعه (رودان))
  reason: The Fuman document directly states that Rudkhan Castle is in Gilan Province.

## 4979425#0 [single] (1 slot(s))
Q: چه عواملی موجب اختلالات خواب می شود؟
  required: 348973#0 :: اختلال خواب
  excluded: 145473#24 (خواب), 33525#24 (خودکشی)
  reason: Only 348973#0 identifies causes of sleep disorders; the others describe types or consequences of sleep disorders.

## 5658206#0 [single] (1 slot(s))
Q: جمعیت یهودیان در ایزاد به چند نفر می رسد؟
  required: 19818#39 :: یزد
  excluded: 51888#2 (یهودیت), 67622#16 (یهودیان)
  reason: The Yazd document states that its Jewish population was estimated at 6,000 before the revolution.

## 344741#0 [single] (1 slot(s))
Q: محله‌های قدیمی شهر تهران کدامند؟
  required: 2681#1 :: محله‌های تهران
  excluded: 21554#3 (منطقه ۹ شهرداری تهران), 2681#12 (محله‌های تهران), 2681#9 (محله‌های تهران)
  reason: This document explicitly names the four neighborhoods of old Tehran; the others list unrelated neighborhoods.

## 1338719#0 [single] (1 slot(s))
Q: چه گونه ای از حیوانات در معرض خطر انقراض قرار دارند؟
  required: 288295#8 :: میمون انسان‌نما
  excluded: 2626337#2 (لقمه‌ماهی), 367433#2 (انقراض), 4348915#1 (انجمن جهانی پرندگان)
  reason: The document directly names endangered chimpanzees and gorillas, which fully answers the question with specific animal examples.

## 184925#0 [single] (1 slot(s))
Q: بازارگانی و تجارت در قرون وسطا چگونه انجام می گرفت؟
  required: ALT[22172#53,5158768#9] :: قرون وسطی | تاریخ اقتصادی اروپا
  excluded: 23508#5 (طراحی صنعتی), 5109545#3 (بازار مکاره)
  reason: Either near-duplicate overview covers the main medieval trade networks, markets, and financial practices; the others add nonessential detail.

## 17809#0 [single] (1 slot(s))
Q: علم فیزیک و شیمی چگونه به هم مرتبط هستند؟
  required: 21811#2 :: شیمی‌فیزیک
  excluded: 21811#1 (شیمی‌فیزیک), 233526#2 (فیزیک ماده چگال), 285711#6 (فیزیک فضا)
  reason: Document 21811#2 directly explains the close relationship through physical chemistry and gives relevant examples; the others are unnecessary or narrower.

## 434744#0 [single] (1 slot(s))
Q: باباطاهر شاعر معروف ایرانی در چه قرنی زندگی می کرد؟
  required: ALT[21388#0,408221#2,657693#1] :: باباطاهر | فایز دشتی | آرامگاه باباطاهر (همدان)
  excluded: 21388#1 (باباطاهر)
  reason: Each included document identifies Baba Taher with the fifth century, while the first and third give a more precise range.

## 2430114#0 [single] (1 slot(s))
Q: جایزه صلح نوبل به چه کسانی تعلق می گیرد؟
  required: ALT[67799#1,67799#2,68032#0] :: جایزه صلح نوبل | جایزه صلح نوبل | فهرست برندگان جایزه صلح نوبل
  excluded: 68032#1 (فهرست برندگان جایزه صلح نوبل)
  reason: Any one of these documents states the peace-related efforts for which the prize is awarded.

## 4809078#0 [single] (1 slot(s))
Q: از فناوری‌های فیلمبرداری در کجا استفاده می شود؟
  required: 4743#43 :: فیلم
  excluded: 219837#14 (فناوری هسته‌ای), 4855650#8 (رادیولوژی از راه دور), 5641236#5 (تصویربرداری میکروسکوپی با نور زمینه تاریک)
  reason: This document describes analog and digital video technologies used to record films and compares them with television.

## 2325660#0 [MULTI] (2 slot(s))
Q: بازیهای المپیک شامل چه ورزشهایی است؟
  required: 1027#74 :: بازی‌های المپیک
  required: 1027#75 :: بازی‌های المپیک
  excluded: 282198#1 (بازی‌های جهانی), 533724#31 (بازی‌های آسیایی ۲۰۱۴)
  reason: The two documents provide complementary information about summer and winter Olympic sports.

## 2677583#0 [single] (1 slot(s))
Q: بازی های ویدئویی توسط چه شرکتی عرضه می شود؟
  required: 1372698#2 :: توسعه‌دهنده بازی ویدئویی
  excluded: 1372698#11 (توسعه‌دهنده بازی ویدئویی), 2174282#0 (نسل هشتم کنسول‌های بازی ویدئویی), 221770#1 (اکس‌باکس (برند)), 5819246#1 (کنسول بازی ویدئویی خانگی), 630849#11 (کنسول بازی ویدئویی), 651343#1 (آتاری ۲۶۰۰), 712137#0 (نسل سوم کنسول‌های بازی ویدئویی)
  reason: This document identifies video game publishers and gives examples, which fully answers who publishes video games.

## 5225954#0 [single] (1 slot(s))
Q: داروها با چند گونه مورد استفاده قرار می گیرند؟
  required: 3598726#1 :: بیهوش‌کننده عمومی
  excluded: 122929#10 (دارو), 146351#38 (پرتودرمانی), 3598726#2 (بیهوش‌کننده عمومی), 387228#17 (داروهای گیاهی), 99533#7 (شیمی‌درمانی)
  reason: The document explicitly says general anesthetics are used in three forms: gas, vapor, and injection.

## 2465961#0 [single] (1 slot(s))
Q: کدام کشورها در نزدیکی قطب شمال هستند؟
  required: ALT[1470#3,1470#4,171317#6,171317#7] :: شمالگان | شمالگان | قطب شمال | قطب شمال
  excluded: 729743#3 (مناطق قطبی زمین)
  reason: These documents provide the complete list of five countries bordering the Arctic; the remaining document adds countries but does not identify them as Arctic coastal states.

## 5563035#0 [single] (1 slot(s))
Q: دیزنی لند چه نوع فیلم هایی تولید می کند؟
  required: 5333851#1 :: فهرست فیلم‌های استودیوی انیمیشن والت دیزنی
  excluded: 151880#7 (شرکت والت دیزنی), 23470#15 (پیکسار), 3942762#0 (دیزنی‌تون استودیوز), 3964882#1 (استودیوهای والت دیزنی (بربنک)), 5210694#1 (فهرست پرفروش‌ترین فیلم‌های پویانمایی جهان), 5844114#1 (فهرست فیلم‌های بلند پویانمایی تئاتری دیزنی), 5887021#0 (انیمیشن تلویزیونی دیزنی)
  reason: This document identifies Disney Animation’s films as animated feature films, which directly answers the question.

## 450965#0 [single] (1 slot(s))
Q: اعتقادات و باورهای آیین مانوی چیست؟
  required: 53331#33 :: آیین مانوی
  excluded: 135558#11 (عرفان), 53331#2 (آیین مانوی), 53331#34 (آیین مانوی), 53331#35 (آیین مانوی), 53331#65 (آیین مانوی)
  reason: This document covers Manichaean dualism, the soul’s entrapment in matter, salvation through knowledge and asceticism, and the ultimate triumph of light.

## 236780#0 [MULTI] (2 slot(s))
Q: مواد نارسانا و نیمه رسانا به چه موادی می گویند؟
  required: 13118#3 :: مقاومت و رسانایی الکتریکی
  required: ALT[25635#0,3998613#1] :: نیم‌رسانا | نیم‌رسانای آلی
  excluded: 13118#7 (مقاومت و رسانایی الکتریکی), 3998613#9 (نیم‌رسانای آلی), 4347617#4 (اثر پیزومقاومتی)
  reason: The answer needs a definition of nonconductors and a definition of semiconductors; the listed documents provide these separately.

## 4727789#0 [single] (1 slot(s))
Q: ازدواج سفید به چه رابطه ای گفته می شود؟
  required: ALT[3533556#21,654426#2] :: انواع ازدواج | هم‌باشی
  excluded: 2230341#1 (ازدواج سفید), 2230341#6 (ازدواج سفید), 3428171#0 (ازدواج سفید (فرانسوی)), 3428171#4 (ازدواج سفید (فرانسوی))
  reason: Both documents define it as cohabitation and a sexual relationship without a formally registered marriage.
