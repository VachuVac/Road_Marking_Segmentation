# Porovnani pristupu pro detekci vodorovneho dopravniho znaceni

> Source: `before_our_work/konferencni_popis_modelu_vdz_aktualni.txt` (latest version, Czech, unedited text).


V ramci experimentalni casti byly pro analyzu vodorovneho dopravniho znaceni (VDZ) posuzovany tri samostatne pristupy: obecny segmentacni model SAM 3, lokalne trenovany neuronovy model U-Net a matematicky clusterizacni nastroj vyvijeny v prostredi OP_JAK_MATLAB. SegEarth-OV3 byl v predchozich testech rovnez zprovoznen a muze byt uzitecny pro semanticky popis sirsiho dopravniho prostoru, napriklad pro rozliseni vozovky, vegetace, chodniku, zeleznicnich ploch nebo jinych povrchovych trid. V aktualnim hodnoceni VDZ vsak nebyl zahrnut jako primarni metoda, protoze jeho vystup je vhodnejsi pro plosny kontext sceny nez pro presnou extrakci tenkych car, sipek, srafovani a prechodu.

Cilem porovnani nebylo pouze vizualne posoudit, ktery vystup vypada nejlepe, ale odlisit povahu jednotlivych metod. SAM 3 predstavuje univerzalni segmentator rizeny sadou textovych promptu. U-Net je specializovany model trenovany pro binarni detekci VDZ proti pozadi. Clusterizacni metoda neni neuronova sit, ale deterministicky postup zalozeny na barevne a jasove analyze, morfologickych operacich a shlukovani objektu. Tyto tri pristupy proto neposkytuji stejne typy vystupu a neni vhodne je hodnotit pouze jednim cislem bez referencni rucni anotace. Bez referencni masky lze spolehlive uvadet technicke statistiky, casy vypoctu, pocty detekci, plochy masek a vizualni charakter vystupu; skutecna presnost ve smyslu IoU, precision, recall nebo F1 musi byt pocitana az proti overene anotaci.


## SAM 3


SAM 3 byl pouzit jako obecny segmentacni model dostupny pres Hugging Face. Prakticky provoz modelu vyzaduje dostupny checkpoint, platny pristupovy token a lokalni Python prostredi s podporou knihoven pro hluboke uceni. V nasem nastaveni je model spousten lokalne v prostredi conda s nazvem hf_sam3. Tento nazev oznacuje pracovni prostredi, nikoliv to, ze by v aplikaci bezely pouze ulohy SAM. Prostredi je vyuzivano i proto, ze obsahuje knihovny kompatibilni s CUDA a umoznuje spoustet vypocty na GPU. U velkych ortofoto nebo dronovych snimku je GPU zasadni, protoze tiled inference a nasledne renderovani vystupu by na procesoru bylo podstatne pomalejsi.

V aplikaci je SAM 3 veden jako samostatny vystup. Spousti se ve trech urovnich L1, L2 a L3. Uroven L1 slouzi pro vetsi objekty a plochy, zatimco L2 a L3 pracuji detailneji a pri zapnuti volby pro male objekty jsou zpracovavany po dlazdicich. V aktualnim nastaveni je defaultni confidence 0,30 a max strana obrazu muze byt nastavena na 0, coz znamena zpracovani v puvodnim rozliseni bez zmenseni. To je dulezite pro srovnani s ostatnimi metodami, protoze resize by mohl zmenit sirku car, potlacit drobne prvky VDZ a zneprehlednit porovnani masek v pixelech.

Na testovacim snimku 113551_VDBDig_Rozberice_full.jpg o velikosti 8437 x 1653 px bylo pri zpracovani SAM 3 dosazeno 310 surovych detekci. Po volitelnem cisteni duplicit zustalo 186 detekci. Z hlediska rozlozeni detekci bylo nejvice nalezu ve vrstve L3, ktera vytvorila 196 surovych detekci, zatimco L2 vytvorila 109 a L1 pouze 5. Po cisteni zustalo v L3 157 detekci, v L2 26 a v L1 3. Vystup tedy potvrzuje, ze detailni urovne jsou pro VDZ podstatnejsi nez celoplosna uroven L1.

Vizualne SAM 3 dobre zachycuje radu prvku dopravniho znaceni, zejmena pokud jsou kontrastni a tvarem odpovidaji promptum. V testovanem vystupu jsou patrne detekce car, smerovych sipek, srafovani i casti autobusoveho zastavkoveho znaceni. Soucasne se ale objevuje typicky problem obecneho segmentatoru: model zachycuje i prvky, ktere nejsou VDZ nebo jsou pro danou ulohu sporne. V raw vystupu se mohou objevit duplicitni prekryvne masky, rozsahlejsi plochy, evidence marker, spray mark, curb, drainage, photogrammetric target nebo jine objekty, ktere nejsou cilovou kategorii. Cisteni duplicit tyto problemy castecne omezuje, ale jde uz o postprocessing aplikace, nikoliv o vlastnost samotneho modelu.

Vyhodou SAM 3 je univerzalnost a mala zavislost na lokalne anotovanych datech. Model lze vyuzit i v situaci, kdy pro konkretni typ objektu neni pripraven vlastni dataset. Umozni rychle ziskat orientacni masky a ukazat, zda je scenar pro dalsi automatizaci nadejny. Pro VDZ vsak neni SAM 3 optimalizovany jako primarni presny detektor. VDZ tvori velmi uzke, casto prerusovane a castecne opotrebene struktury. Mohou byt zastinene, znecistene, preexponovane nebo barevne podobne okrajum vozovky, obrubnikum a opravovanym mistum asfaltu. SAM proto muze nektere prvky vynechat, jine sloucit s okolim nebo je oznacit ve vice prekryvnych maskach.

Technicky je treba pocitat i s vypocetni narocnosti. U uvedeneho testu trvalo nacteni modelu priblizne 6,3 s, inference L1 priblizne 2,8 s, L2 priblizne 21,4 s a L3 priblizne 75,4 s. Samotne cisteni duplicit trvalo priblizne 157,3 s a renderovani obrazovych vystupu dalsi desitky sekund. Celkovy cas behu byl priblizne 425,3 s. To ukazuje, ze pri plnem rozliseni a pri exportu raw i cistenych vystupu je SAM 3 vyrazne pomalejsi nez specializovany U-Net. Zaroven ale poskytuje bohatsi sadu masek, kterou lze pouzit k vizualnimu pruzkumu sceny.


## U-Net pro VDZ


U-Net byl pouzit jako lokalne trenovany specializovany model pro segmentaci VDZ. Na rozdil od SAM 3 nejde o obecny segmentator sceny, ale o model zamerne omezeny na ulohu "VDZ proti pozadi". Vystupem modelu je pravdepodobnostni maska, ktera vyjadruje, s jakou pravdepodobnosti dany pixel patri do VDZ. Aplikace nasledne provadi prahovani, v aktualnim nastaveni threshold 0,45, a vytvari binarni masku a prekryvnou vrstvu nad puvodnim obrazem. Tento vystup je jednodussi a metodicky cistsi pro srovnani s matematickou clusterizaci, protoze obe metody mohou byt prevedeny na binarni masku VDZ.

Aktualne je v aplikaci nastaven starsi checkpoint U-Netu, protoze pri praktickem testovani daval lepsi vysledky nez noveji pripravena ciste binarni varianta. Starsi model vznikl z vice-tridniho nastaveni, kde byly odlisovany typy znaceni, napr. souvisla cara, prerusovana cara, oddeleni pruhu a pozadi. Pro potreby aktualni aplikace jsou vsak znackove tridy slouceny do jedne kategorie VDZ. Nova binarni varianta byla sice pripravena metodicky cisteji, tedy jako VDZ a pozadi, a byla trenovana se ztratovou funkci BCEWithLogits + Dice, ale v dostupnem trenovani neprinesla lepsi validacni ani vizualni vysledek. Proto byl pro prakticke porovnani ponechan starsi checkpoint.

U-Net pracuje po dlazdicich. Tento pristup je pro VDZ vhodny, protoze tenke carove objekty by pri celoplosnem zmenseni velkeho snimku mohly zaniknout. Tiled inference umoznuje zpracovat puvodni rozliseni a udrzet lokalni detail. Na testovacim snimku 8437 x 1653 px bylo zpracovano 304 dlazdic. Cas inferencni casti byl priblizne 2,3 s, renderovani prekryvu priblizne 0,4 s, render masek priblizne 0,5 s a postprocessing/refined vystup priblizne 4,5 s. Celkovy cas behu byl priblizne 7,9 s. V porovnani se SAM 3 jde tedy o radove rychlejsi metodu.

Na uvedenem testu U-Net oznacil 510 766 pixelu jako VDZ a vytvoril 149 komponent. Vystup vizualne dobre sleduje hlavni bile a zlute znaceni, vcetne podelnych car, srafovani a casti symbolu. Ve srovnani se SAM 3 je vystup mene roztristeny a vice odpovida cilove tride. Typicky ale muze dochazet k falesne pozitivnim nalezum na svetlych hranach vozovky, okrajich asfaltu nebo na plochach s podobnym jasem. Naopak u slabe viditelnych, spinavych nebo prekrytych car muze model cast VDZ vynechat. Prah 0,45 je kompromisem mezi recall a precision: nizsi prah najde vice znaceni, ale muze pridat sum; vyssi prah vystup vycisti, ale ztrati slabe casti znaceni.

Kvalita U-Netu je silne zavisla na datech. Model se zlepsuje pouze tehdy, kdyz trenovaci sada obsahuje dostatecne rozmanite a korektne anotovane priklady. Augmentace, jako posuny, rotace, zmeny jasu nebo generovani dlazdic z vetsich snimku, pomahaji stabilite, ale nenahrazuji nove realne anotace. Pokud dataset obsahuje jen omezeny pocet lokalit nebo podobne pohledy, model se muze naucit jejich specificky vzhled a nemusi se dobre prenest na jine silnice, jine osvetleni, jine vysky letu nebo jiny typ podkladu. Proto je dulezite oddelit trenovaci, validacni a testovaci sadu podle puvodnich fotografii, nikoliv nahodne podle dlazdic. Stejny obraz nebo jeho prekryvajici se vyrezy se nesmi objevit soucasne v trenovani a validaci/testu.

Z hlediska pristupu k modelu je U-Net prakticky nejstabilnejsi. Po natrenovani nepotrebuje token ani stahovani externiho checkpointu, pokud je lokalne ulozen soubor vah. V aplikaci je checkpoint ulozen jako unet.pt. Model je proto vhodny pro opakovatelne lokalni zpracovani a pro experimenty, kde je treba porovnavat stejne obrazky za stejnych podminek. Omezujicim faktorem neni pristup k modelu, ale kvalita vlastnich anotaci a spravne nastaveni prahu a postprocessingu.


## Matematicka clusterizace


Matematicka clusterizace v OP_JAK_MATLAB predstavuje nezavislou metodu, ktera neni zalozena na uceni neuronove site. Vychazi z obrazove analyzy, predevsim z barevnych a jasovych charakteristik pixelu, z morfologickych operaci a z nasledneho shlukovani objektu. Pristup je deterministicky: pri stejnem vstupu a stejnem nastaveni toleranci dava stejny vysledek. To je vyhodne pro technickou reprodukovatelnost a pro vysvetleni postupu v konferencnim prispevku.

Zakladem clusterizace je vytvoreni binarni masky z vybranych barevnych kategorii. Pro VDZ jsou relevantni zejmena svetle a zlute znacky, tedy pixely odpovidajici barevnym vzorkum vodorovneho znaceni. Uzivatel muze ovlivnit tolerance, prahove hodnoty a navazne morfologicke operace. Po vytvoreni masky lze odstranit male objekty, vyplnit diry, provest erozi nebo dilataci a nasledne objekty shlukovat pomoci DBSCAN. Clusterizace tak nevyhledava "vyznam" objektu, ale seskupuje obrazove nalezy podle prostorove blizkosti a geometricke soudrznosti.

Na testovacim snimku 113551_VDBDig_Rozberice_full.jpg byl pro clusterizacni export vytvoren vystup v puvodnim rozliseni 8437 x 1653 px. Exportovana maska obsahovala 478 592 pixelu clusteru a 158 cluster labels. Vystup byl ulozen jako overlay nad puvodnim obrazem, samostatne barevne clustery a binarni maska. Pro ucely porovnani s AI modely je zasadni, ze export nevznika jako screenshot MATLAB okna, ale primo slozenim puvodniho obrazu a clusterRGB matice. Tim je zachovana pixelova geometrie 1:1 a vystup lze porovnavat s maskami U-Netu nebo SAM 3 bez zkresleni zpusobeneho velikosti okna, DPI nebo kompresi nahledu.

Silnou strankou clusterizace je kontrolovatelnost. Pokud je VDZ v obraze dobre odlisitelne barvou a jasem, metoda muze vytvorit velmi cisty vystup. Je vhodna i jako podklad pro navazne geometricke zpracovani, napr. skeletonizaci, vyhlazeni hran nebo vektorovy export. To je rozdil proti beznemu segmentacnimu modelu: vystup clusterizace je od zacatku navrzen tak, aby mohl byt dale technicky zpracovan, editovan a preveden do geometrii.

Slabinou je zavislost na vzhledu konkretni fotografie. Clusterizace nerozumi tomu, co je silnice, sipka nebo prechod. Pokud se v obraze vyskytuje svetly obrubnik, bila plocha mimo vozovku, reflexe, stin, prepalena cast snimku nebo betonova hrana, muze byt zahrnuta do masky stejne jako VDZ. Naopak opotrebene, spinave nebo zastinene znaceni muze byt potlaceno. Metoda proto vyzaduje kalibraci barevnych vzorku a casto take rucni kontrolu. Je velmi dobra jako transparentni technicky pristup, ale mene univerzalni nez neuronovy model trenovany na rozmanitejsich datech.


## Srovnani aktualnich vystupu


Aktualni vystupy ukazuji, ze pro detekci VDZ maji jednotlive metody odlisnou roli. SAM 3 poskytuje bohatou segmentaci a umi najit mnoho detailu, ale jeho raw vystup obsahuje duplicity a casti sceny mimo cilovou kategorii. Cisteni duplicit zlepsuje prehlednost, ale prodluzuje vypocet a muze ovlivnit vysledek pravidly aplikace. SAM 3 je proto vhodny jako obecny pruzkumny nastroj a doplnkova metoda, nikoliv jako nejrychlejsi a nejcistsi produkcni detektor VDZ.

U-Net poskytuje nejrychlejsi a nejvice cilove orientovany vystup. Jeho maska je zamerena primo na VDZ a v testovanem pripadu dobre pokryva hlavni dopravni znaceni. V porovnani se SAM 3 je vystup jednodussi a vhodnejsi pro dalsi metricke porovnani. Soucasne ale plati, ze jeho kvalita je limitovana datasetem. Pro dalsi zlepseni nebude rozhodujici pouze delsi trenovani, ale hlavne doplneni rucne anotovanych scen, zejmena problematickych pripadu se stiny, opotrebenim, nizkym kontrastem a svetlymi falesnymi objekty.

Clusterizace je oproti obema AI modelum mene autonomni, ale vysoce vysvetlitelna. Umoznuje presne popsat, z jakych barevnych pravidel a morfologickych kroku vystup vznikl. Je vhodna jako referencni nebo doplnkovy postup, zejmena pokud je potreba zachovat plne rozliseni, rucne doladit masku a navazat na geometricke zpracovani. V aktualnim testu vytvorila podobny pocet prostorovych prvku jako U-Net, ale princip vzniku je zcela jiny: U-Net pracuje s naucenou vizualni reprezentaci, clusterizace s explicitnimi pravidly.

Z metodickeho hlediska je vhodne tyto vystupy udrzovat oddelene. Pokud by se masky smichaly prilis brzy, nebylo by jasne, ktery nastroj prispel ke spravnemu nalezu a ktery vytvoril chybu. Samostatne vystupy SAM 3, U-Netu a clusterizace umoznuji analyzovat typicke chyby: u SAM 3 duplicity a semanticky sirsi nalezy, u U-Netu chybne pozitivni svetle linie nebo vynechani slabeho znaceni, u clusterizace citlivost na barvu a osvetleni. Kombinovany VDZ vystup muze byt uzitecny az nasledne, napr. jako sjednoceni nebo prunik U-Netu a clusterizace, pripadne jako pravidlo, ktere vezme U-Net jako hlavni masku a clusterizaci jako kontrolni vrstvu.


## Presnost a interpretace metrik


Pri popisu vysledku je nutne rozlisovat modelove skore, technicke statistiky a skutecnou presnost. Confidence u SAM 3 vyjadruje vnitrni jistotu modelu pro konkretni detekci. Pravdepodobnostni maska U-Netu vyjadruje odhad modelu pro kazdy pixel. Pocet pixelu clusterizace vyjadruje rozsah objektu vybranych pravidly. Ani jedno z techto cisel samo o sobe nerika, kolik VDZ bylo nalezeno spravne vuci realite. Skutecne hodnoty precision, recall, F1 nebo IoU lze spocitat pouze tehdy, kdy existuje rucne overena referencni maska.

Pro budouci kvantitativni hodnoceni by proto mela byt vytvorena mala, ale kvalitni testovaci sada rucne anotovanych snimku. Ta by mela zahrnovat ruzne typy VDZ: podelne cary, prerusovane cary, sipky, prechody, srafovani, BUS oznaceni, okraje pruhu a opotrebene znaceni. Zaroven musi obsahovat obtizne negativni oblasti, jako jsou obrubniky, betonove hrany, stiny, svetle opravy vozovky, mericke znacky nebo bile objekty mimo komunikaci. Teprve proti takove sade lze korektne rict, zda je presnejsi U-Net, SAM 3 nebo matematicka clusterizace.


## Shrnuti


Pro aktualni ulohu VDZ se jako hlavni prakticky pouzitelne metody jevi U-Net a matematicka clusterizace, pricemz kazda ma jinou roli. U-Net je rychly, automaticky a specializovany na vizualni podobu VDZ, ale potrebuje kvalitni trenovaci data. Clusterizace je transparentni, nastavitelna a dobre navazuje na technicke zpracovani, ale je citliva na obrazove podminky. SAM 3 je univerzalni a uzitecny pro pruzkum sceny a doplnkove segmentace, ale pro cistou produkcni extrakci VDZ vyzaduje filtrovani a je vypocetne narocnejsi. SegEarth-OV3 je vhodne popsat oddelene v casti venovane semanticke analyze celeho dopravniho prostoru, nikoliv jako primarni nastroj pro detekci VDZ.
